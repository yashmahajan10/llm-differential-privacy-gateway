"""AnalyticsService (section 3.D) - the transport-agnostic core of a DP deployment.

Everything needed to serve differentially private answers over one dataset, with none
of the transport. FastAPI, the MCP server, and tests all construct one of these and call
the same four methods; the HTTP/stdio/elicitation specifics stay in the surface above.

The service owns no privacy logic of its own. It wires together the already-trusted
validator, engine, accountant, and persistent store - exactly the wiring the FastAPI
handler used to inline. Moving that wiring here changes no guarantee: the validator still
gates, the engine still clamps/noises/charges, and the persisted store still enforces
anti-reset. It is above the trust boundary, a composition root, not a policy of its own.

Budget key. The accountant is keyed to (identity, epoch, dataset_id). dataset_id enters
the key by scoping the epoch (see _scoped_epoch): distinct datasets never share a ledger.
The single-dataset legacy deployment passes dataset_id=None and keeps the bare epoch, so
an existing budget stays on its original (identity, epoch) ledger rather than being reset
onto a scoped one.

Store lifetime. A fresh budget store is opened per call, not held for the service's life:
SQLite connections are thread-affine and FastAPI answers each request on a threadpool
thread, so a single shared store would break under concurrency. The store is a cache; the
file is the truth. (The section 3.D sketch passes a store instance; the running code
opens per call for exactly this reason.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import duckdb

from api.policy import build_rule, derive_delta
from engine.accountant import BudgetAccountant, BudgetReport
from engine.ast import Query
from engine.budget_store import BudgetStore, SQLiteBudgetStore
from engine.engine import Engine
from engine.result import DPResult, HistogramResult, Refusal
from engine.schema import Schema
from service.audit import AuditLog, new_record
from validation.policy import ValidationConfig
from validation.repair import Compiler, CompilerUnavailableError, repair_loop
from validation.result import Refused, Rejected
from validation.validator import Validator

StoreFactory = Callable[[str | Path], BudgetStore]


@dataclass(frozen=True)
class SchemaColumn:
    name: str
    kind: str
    value_range: tuple[float, float] | None
    categories: tuple[str, ...] | None


@dataclass(frozen=True)
class SchemaReport:
    """The published columns of this dataset - what the compiler is allowed to see."""

    columns: tuple[SchemaColumn, ...]


@dataclass(frozen=True)
class BudgetReportView:
    """The budget state for one identity, plus the display fields the surface echoes.

    `report` is the rule-rendered ledger view; `epoch` is the bare configured epoch for
    display (not the dataset-scoped key), so the reported epoch is unchanged by scoping.
    """

    identity: str
    epoch: str
    per_query_epsilon: float
    can_afford: bool
    report: BudgetReport


@dataclass(frozen=True)
class NLAnswer:
    """A natural-language question that compiled to a valid AST and was answered: the
    engine result plus the validated AST that produced it, so the surface can echo what
    actually ran (the auditability the API's query-echo depends on)."""

    query: Query
    result: DPResult | HistogramResult | Refusal


def _scoped_epoch(epoch: str, dataset_id: str | None) -> str:
    """Fold dataset_id into the epoch so the budget key is (identity, epoch, dataset_id)
    without changing the store's (identity, epoch) schema. dataset_id=None is the
    single-dataset legacy scope: the bare epoch, so an existing ledger is preserved."""
    return epoch if dataset_id is None else f"{epoch}@{dataset_id}"


class AnalyticsService:
    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        schema: Schema,
        store_path: str | Path,
        *,
        total_epsilon: float,
        per_query_epsilon: float,
        epoch: str,
        composition: str,
        compiler: Compiler | None = None,
        dataset_id: str | None = None,
        delta: float | None = None,
        validation_config: ValidationConfig | None = None,
        store_factory: StoreFactory = SQLiteBudgetStore,
        table: str = "data",
        contribution_bound: int = 1,
        audit_log: AuditLog | None = None,
    ) -> None:
        self._conn = conn
        self._schema = schema
        self._store_path = Path(store_path)
        self._compiler = compiler
        self._validator = Validator(schema, config=validation_config)
        self._total_epsilon = total_epsilon
        self._per_query_epsilon = per_query_epsilon
        self._epoch = epoch
        self._composition = composition
        self._dataset_id = dataset_id
        self._store_factory = store_factory
        self._table = table
        # Append-only record of every answered release, below the trust boundary. None
        # disables auditing (existing surfaces/tests); a deployment passes a JsonlAuditLog.
        self._audit_log = audit_log
        # The privacy unit's k, passed to every Engine so Δf is calibrated to one entity
        # (k rows) rather than one row. 1 for the row unit; the policy layer derives it.
        self._contribution_bound = contribution_bound
        # delta is derived from the served dataset's size (kept far below 1/n) unless an
        # explicit policy/deployment override is supplied. Derived once at construction:
        # the row count is fixed for the life of the loaded table.
        if delta is not None:
            self._delta = delta
        else:
            n = conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]
            self._delta = derive_delta(n)

    # --- config the surface may need to echo -----------------------------------------

    @property
    def compiler(self) -> Compiler | None:
        return self._compiler

    @property
    def epoch(self) -> str:
        return self._epoch

    @property
    def per_query_epsilon(self) -> float:
        return self._per_query_epsilon

    # --- reports ---------------------------------------------------------------------

    def schema_report(self) -> SchemaReport:
        return SchemaReport(
            columns=tuple(
                SchemaColumn(
                    name=spec.name,
                    kind=spec.kind,
                    value_range=spec.value_range,
                    categories=spec.categories,
                )
                for spec in self._schema.columns.values()
            )
        )

    def budget_report(self, identity: str) -> BudgetReportView:
        # A store per call: SQLite serializes concurrent charges on the file, and its
        # connections must stay on the thread that created them.
        store = self._store_factory(self._store_path)
        try:
            acct = self._accountant(identity, store)
            report = acct.report()
            can_afford = acct.can_afford(self._per_query_epsilon)
        finally:
            store.close()
        return BudgetReportView(
            identity=identity,
            epoch=self._epoch,
            per_query_epsilon=self._per_query_epsilon,
            can_afford=can_afford,
            report=report,
        )

    # --- execution -------------------------------------------------------------------

    def execute(
        self, query: Query, identity: str
    ) -> Rejected | DPResult | HistogramResult | Refusal:
        """Answer an already-built (untrusted) AST under DP. This is a direct-AST path -
        the MCP structured tools and any other transport hand it a query the agent built,
        so the full validation layer must run here, below every surface. The trusted
        validator gates first (allowlist, declared-range, group-cardinality, and the
        filter-narrowing/max-filters guards); on failure it returns a structured Rejected
        and nothing is opened or charged - a rejection spends no budget. Only an accepted
        query reaches the engine, which charges, clamps, noises, and refuses on
        exhaustion."""
        outcome = self._validator.validate(query)
        if isinstance(outcome, Rejected):
            return outcome
        store = self._store_factory(self._store_path)
        try:
            engine = Engine(
                # A cursor per call: DuckDB connections are not safe for concurrent
                # cross-thread use; cursors share the loaded table.
                self._conn.cursor(),
                self._schema,
                self._accountant(identity, store),
                table=self._table,
                contribution_bound=self._contribution_bound,
            )
            result = engine.answer(query, self._per_query_epsilon)
        finally:
            store.close()
        # Audit only what actually released an answer. A Refusal charged nothing and
        # disclosed nothing, so it is not an answered release; the store is already closed,
        # so a slow filesystem write never holds the budget transaction open.
        self._audit(query, identity, result)
        return result

    def answer_nl(self, question: str, identity: str) -> Refused | NLAnswer:
        """Compile a natural-language question to a candidate AST via the bounded repair
        loop, then answer it. Returns a Refused when no compliant query is found (spending
        nothing) or an NLAnswer with the validated AST and the engine result. Raises
        CompilerUnavailableError when no compiler is configured, or when the compiler
        itself is unreachable (billing/network) - both fail closed, nothing runs."""
        if self._compiler is None:
            raise CompilerUnavailableError(
                "no NL compiler configured - set ANTHROPIC_API_KEY"
            )
        outcome = repair_loop(self._compiler, self._validator, question)
        if isinstance(outcome, Refused):
            return outcome
        result = self.execute(outcome.query, identity)
        return NLAnswer(query=outcome.query, result=result)

    # --- internals -------------------------------------------------------------------

    def _audit(
        self,
        query: Query,
        identity: str,
        result: Rejected | DPResult | HistogramResult | Refusal,
    ) -> None:
        """Record one answered release. Only DPResult/HistogramResult carry a charged
        epsilon and a remaining budget; a Refusal released nothing and is skipped. The
        charged/remaining figures come from the result, so the trail matches the ledger."""
        if self._audit_log is None:
            return
        if not isinstance(result, (DPResult, HistogramResult)):
            return
        self._audit_log.record(
            new_record(
                identity=identity,
                epoch=self._epoch,
                dataset_id=self._dataset_id,
                query=query,
                epsilon_charged=result.epsilon_spent,
                remaining_epsilon=result.remaining_budget,
            )
        )

    def _accountant(self, identity: str, store: BudgetStore) -> BudgetAccountant:
        return BudgetAccountant(
            store=store,
            identity=identity,
            epoch=_scoped_epoch(self._epoch, self._dataset_id),
            total_epsilon=self._total_epsilon,
            delta=self._delta,
            rule=build_rule(self._composition),
        )
