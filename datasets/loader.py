"""Load and lint a dataset policy. Fail closed.

`load_policy` parses an owner's YAML (or an already-parsed mapping) into the frozen
`DatasetPolicy` dataclasses and then lints it. `lint_policy` is the fail-closed check: it
raises `PolicyError` (collecting every failure it finds, so the owner sees them all at once)
and returns a list of non-fatal `PolicyWarning` strings.

The linter never reads data. Its structure-dependent checks (a published column exists in
the source; its declared kind matches the source dtype) take a *structural schema*: a mapping
of column name -> dtype token, names and dtypes only. That mapping cannot carry a value, so a
data-derived range or category can never enter the policy through the linter. Extracting the
structural schema from the source is the ingestion layer's job; here it is injected, and is
optional (the pure-policy checks run without it).
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Mapping

from datasets.dataset_policy import (
    ALL_OPS,
    CATEGORICAL_ONLY_OPS,
    NUMERIC_ONLY_OPS,
    BudgetPolicy,
    ColumnPolicy,
    CsvReadOptions,
    DatasetPolicy,
    DatasetSource,
    PrivacyUnit,
)
from validation.policy import ValidationConfig

# Composition rules the accountant knows how to build (see api/policy.build_rule).
_KNOWN_COMPOSITIONS = frozenset({"hybrid", "hybrid-zcdp", "pure", "pure-eps"})

# Warn (do not fail) when a numeric range is tight relative to its own magnitude: a range
# hugging its endpoints smells fitted-to-data. Relative width keeps legitimately small-scale
# ranges (e.g. [0, 1]) from tripping it, while flagging e.g. [1000, 1001].
TIGHT_RANGE_RATIO = 0.01

# Structural dtype -> kind. Substring match against a lowercased dtype token, so DuckDB's
# and SQLite's type spellings both classify. Temporal is called out separately because a
# date/timestamp column is identifying and must not be published as-is.
_NUMERIC_DTYPES = ("int", "dec", "numeric", "double", "float", "real")
_CATEGORICAL_DTYPES = ("varchar", "char", "text", "string", "str", "bool", "enum", "uuid")
_TEMPORAL_DTYPES = ("date", "time", "timestamp", "interval")

StructuralSchema = Mapping[str, str]


class PolicyError(Exception):
    """A dataset policy failed a fail-closed linter check. It will not load."""


class PolicyWarning(UserWarning):
    """A non-fatal risk in a dataset policy, surfaced for owner review."""


def structural_kind(dtype: str) -> str:
    """Classify a source dtype token into "numeric" | "categorical" | "temporal" | "unknown".
    Structure only — this never looks at a value."""
    d = dtype.strip().lower()
    if any(t in d for t in _TEMPORAL_DTYPES):
        return "temporal"
    if any(t in d for t in _NUMERIC_DTYPES):
        return "numeric"
    if any(t in d for t in _CATEGORICAL_DTYPES):
        return "categorical"
    return "unknown"


# --- parsing (fail closed on malformed structure) ------------------------------------


def _reject_unknown(d: Mapping, allowed: set[str], ctx: str) -> None:
    extra = set(d) - allowed
    if extra:
        raise PolicyError(f"{ctx}: unknown key(s) {sorted(extra)}")


def _require(d: Mapping, key: str, ctx: str):
    if key not in d:
        raise PolicyError(f"{ctx}: missing required key '{key}'")
    return d[key]


def _parse_range(raw, ctx: str) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise PolicyError(f"{ctx}: range must be a [min, max] pair")
    lo, hi = raw
    try:
        return (float(lo), float(hi))
    except (TypeError, ValueError):
        raise PolicyError(f"{ctx}: range bounds must be numbers")


def _parse_column(name: str, raw: Mapping) -> ColumnPolicy:
    ctx = f"column '{name}'"
    if not isinstance(raw, Mapping):
        raise PolicyError(f"{ctx}: must be a mapping")
    _reject_unknown(raw, {"publish", "kind", "range", "value_range", "categories", "ops"}, ctx)
    if "range" in raw and "value_range" in raw:
        raise PolicyError(f"{ctx}: declare 'range' or 'value_range', not both")
    value_range = _parse_range(raw.get("value_range", raw.get("range")), ctx)
    categories = raw.get("categories")
    if categories is not None:
        if not isinstance(categories, (list, tuple)):
            raise PolicyError(f"{ctx}: categories must be a list")
        categories = tuple(categories)
    ops = raw.get("ops")
    if ops is not None:
        if not isinstance(ops, (list, tuple)):
            raise PolicyError(f"{ctx}: ops must be a list")
        ops = tuple(str(o) for o in ops)
    return ColumnPolicy(
        name=name,
        publish=bool(raw.get("publish", False)),
        kind=raw.get("kind"),
        value_range=value_range,
        categories=categories,
        ops=ops,
    )


def _parse_csv_options(raw: Mapping) -> CsvReadOptions:
    ctx = "source.csv"
    if not isinstance(raw, Mapping):
        raise PolicyError(f"{ctx}: must be a mapping")
    _reject_unknown(raw, {"header", "names", "delim", "trim_strings"}, ctx)
    names = raw.get("names")
    if names is not None:
        if not isinstance(names, (list, tuple)):
            raise PolicyError(f"{ctx}: names must be a list")
        names = tuple(str(n) for n in names)
    return CsvReadOptions(
        header=bool(raw.get("header", True)),
        names=names,
        delim=str(raw.get("delim", ",")),
        trim_strings=bool(raw.get("trim_strings", False)),
    )


def _parse_policy(d: Mapping) -> DatasetPolicy:
    if not isinstance(d, Mapping):
        raise PolicyError("policy: must be a mapping")
    _reject_unknown(
        d, {"dataset_id", "source", "privacy_unit", "columns", "budget", "limits"}, "policy"
    )

    src = _require(d, "source", "policy")
    _reject_unknown(src, {"path", "format", "table", "csv"}, "source")
    fmt = str(_require(src, "format", "source"))
    csv_raw = src.get("csv")
    if csv_raw is not None and fmt.lower() != "csv":
        raise PolicyError(f"source: csv read options are only valid when format is 'csv', not '{fmt}'")
    source = DatasetSource(
        path=str(_require(src, "path", "source")),
        format=fmt,
        table=str(src.get("table", "data")),
        csv=_parse_csv_options(csv_raw) if csv_raw is not None else None,
    )

    pu = _require(d, "privacy_unit", "policy")
    _reject_unknown(pu, {"kind", "entity_column", "max_contributions"}, "privacy_unit")
    privacy_unit = PrivacyUnit(
        kind=str(_require(pu, "kind", "privacy_unit")),
        entity_column=pu.get("entity_column"),
        max_contributions=pu.get("max_contributions"),
    )

    cols_raw = _require(d, "columns", "policy")
    if not isinstance(cols_raw, Mapping):
        raise PolicyError("columns: must be a mapping of name -> column policy")
    columns = tuple(_parse_column(name, raw) for name, raw in cols_raw.items())

    b = _require(d, "budget", "policy")
    _reject_unknown(
        b,
        {"total_epsilon", "per_query_epsilon", "epoch", "composition", "delta_override"},
        "budget",
    )
    budget = BudgetPolicy(
        total_epsilon=float(_require(b, "total_epsilon", "budget")),
        per_query_epsilon=float(_require(b, "per_query_epsilon", "budget")),
        epoch=str(b.get("epoch", "v1")),
        composition=str(b.get("composition", "hybrid")),
        delta_override=(None if b.get("delta_override") is None else float(b["delta_override"])),
    )

    limits_raw = d.get("limits")
    if limits_raw is None:
        limits = ValidationConfig()
    else:
        _reject_unknown(limits_raw, {"max_groups", "max_filters", "min_window_fraction"}, "limits")
        limits = ValidationConfig(
            max_groups=int(limits_raw.get("max_groups", ValidationConfig.max_groups)),
            max_filters=int(limits_raw.get("max_filters", ValidationConfig.max_filters)),
            min_window_fraction=float(
                limits_raw.get("min_window_fraction", ValidationConfig.min_window_fraction)
            ),
        )

    return DatasetPolicy(
        dataset_id=str(_require(d, "dataset_id", "policy")),
        source=source,
        privacy_unit=privacy_unit,
        columns=columns,
        budget=budget,
        limits=limits,
    )


# --- the linter (fail closed) --------------------------------------------------------


def _lint_privacy_unit(
    policy: DatasetPolicy,
    structural: StructuralSchema | None,
    errors: list[str],
    warnings_out: list[str],
) -> None:
    pu = policy.privacy_unit
    if pu.kind not in ("row", "entity"):
        errors.append(f"privacy_unit kind must be 'row' or 'entity', got '{pu.kind}'")
        return
    if pu.kind != "entity":
        return

    # An entity unit needs both an entity column and a per-entity row cap. The cap is what
    # every op's sensitivity is scaled by, so a bad k silently mis-calibrates every release:
    # require an integer >= 1, rejecting bool explicitly (True == 1 but a bool here is a
    # malformed policy, not k = 1).
    if pu.entity_column is None:
        errors.append("entity privacy_unit requires entity_column")
    if pu.max_contributions is None:
        errors.append("entity privacy_unit requires max_contributions")
    else:
        k = pu.max_contributions
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            errors.append(
                f"entity privacy_unit max_contributions must be an integer >= 1, got {k!r}"
            )

    # The entity column must exist in the source (checked only when the structure is known);
    # partitioning on a missing column at ingestion would otherwise fail late and opaquely.
    if pu.entity_column is not None and structural is not None and pu.entity_column not in structural:
        errors.append(
            f"entity privacy_unit entity_column '{pu.entity_column}' is not present in the source"
        )

    # A published entity column is filterable, and a filter on a per-entity identifier
    # narrows toward one entity — single-person-filter-shaped. Warn, do not fail: DP still
    # bounds what such a query reveals, but the owner should confirm the id is meant to be
    # queryable rather than just the unit key.
    if pu.entity_column is not None and any(c.name == pu.entity_column for c in policy.published()):
        warnings_out.append(
            f"entity privacy_unit entity_column '{pu.entity_column}' is published and therefore "
            "filterable; a filter on a per-entity identifier narrows to one entity — confirm it "
            "should be queryable"
        )


def _lint_budget(b: BudgetPolicy, errors: list[str]) -> None:
    if not b.total_epsilon > 0:
        errors.append("budget total_epsilon must be positive")
    if not b.per_query_epsilon > 0:
        errors.append("budget per_query_epsilon must be positive")
    if b.total_epsilon > 0 and b.per_query_epsilon > b.total_epsilon:
        errors.append("budget per_query_epsilon exceeds total_epsilon")
    if b.composition not in _KNOWN_COMPOSITIONS:
        errors.append(
            f"budget composition '{b.composition}' is unknown "
            f"(expected one of {sorted(_KNOWN_COMPOSITIONS)})"
        )
    if b.delta_override is not None and not (0.0 < b.delta_override < 1.0):
        errors.append("budget delta_override must lie in (0, 1)")


def _lint_column(
    c: ColumnPolicy,
    limits: ValidationConfig,
    structural: StructuralSchema | None,
    errors: list[str],
    warnings_out: list[str],
) -> None:
    ctx = f"column '{c.name}'"

    if c.kind is None:
        errors.append(f"{ctx}: a published column must declare a kind")
        return
    if c.kind not in ("numeric", "categorical"):
        errors.append(f"{ctx}: kind must be 'numeric' or 'categorical', got '{c.kind}'")
        return

    # Structure-dependent checks, only when a structural schema is supplied.
    if structural is not None:
        if c.name not in structural:
            errors.append(f"{ctx}: published column is not present in the source")
        else:
            sk = structural_kind(structural[c.name])
            if sk != c.kind:
                errors.append(
                    f"{ctx}: declared kind '{c.kind}' does not match source dtype "
                    f"'{structural[c.name]}' (classified as '{sk}')"
                )

    ops = c.effective_ops()
    for op in ops:
        if op not in ALL_OPS:
            errors.append(f"{ctx}: unknown op '{op}'")
        elif c.kind == "numeric" and op in CATEGORICAL_ONLY_OPS:
            errors.append(f"{ctx}: op '{op}' is not legal for a numeric column")
        elif c.kind == "categorical" and op in NUMERIC_ONLY_OPS:
            errors.append(f"{ctx}: op '{op}' is not legal for a categorical column")

    if c.kind == "numeric":
        if c.is_summable() and c.value_range is None:
            errors.append(
                f"{ctx}: allows sum/avg but declares no value range; a bounded aggregate "
                "with no range has unbounded sensitivity and must be rejected, never executed"
            )
        if c.value_range is not None:
            lo, hi = c.value_range
            if not (math.isfinite(lo) and math.isfinite(hi)):
                errors.append(f"{ctx}: value range must be finite")
            elif lo >= hi:
                errors.append(f"{ctx}: value range is inverted or zero-width ({lo}, {hi})")
            else:
                denom = max(abs(lo), abs(hi), 1.0)
                if (hi - lo) / denom < TIGHT_RANGE_RATIO:
                    warnings_out.append(
                        f"{ctx}: value range ({lo}, {hi}) is suspiciously tight relative to its "
                        "magnitude; confirm it is a public-domain bound, not fitted to data"
                    )

    if c.kind == "categorical":
        if "histogram" in ops and not c.categories:
            errors.append(f"{ctx}: allows histogram but declares no categories")
        if c.categories is not None:
            if not all(isinstance(x, str) for x in c.categories):
                errors.append(f"{ctx}: categories must all be strings")
            elif len(c.categories) > limits.max_groups:
                warnings_out.append(
                    f"{ctx}: declares {len(c.categories)} categories, above the max_groups cap "
                    f"({limits.max_groups}); a histogram over it will be mostly noise"
                )


def lint_policy(policy: DatasetPolicy, structural_schema: StructuralSchema | None = None) -> list[str]:
    """Lint a policy. Raise PolicyError (with every failure found) if it must not load;
    otherwise return the list of non-fatal warning messages.

    `structural_schema` maps column name -> source dtype token (names and dtypes only). When
    provided, the existence and kind/dtype checks run; when omitted, only the pure-policy
    checks run. It has no channel for a value, so it can never introduce a data-derived range.
    """
    errors: list[str] = []
    warnings_out: list[str] = []

    _lint_privacy_unit(policy, structural_schema, errors, warnings_out)
    _lint_budget(policy.budget, errors)
    for c in policy.published():
        _lint_column(c, policy.limits, structural_schema, errors, warnings_out)

    if errors:
        raise PolicyError(
            f"dataset policy '{policy.dataset_id}' failed to load:\n  - " + "\n  - ".join(errors)
        )
    return warnings_out


# --- public entry point --------------------------------------------------------------


def load_policy(
    source: Mapping | str | os.PathLike,
    structural_schema: StructuralSchema | None = None,
) -> DatasetPolicy:
    """Load and lint a dataset policy, failing closed. `source` is a parsed mapping or a path
    to a YAML file. Any warnings are emitted via the `warnings` module and also available by
    calling `lint_policy` directly."""
    import dataclasses

    policy_dir: Path | None = None
    if isinstance(source, Mapping):
        raw = source
    else:
        policy_path = Path(source).resolve()
        policy_dir = policy_path.parent
        text = policy_path.read_text()
        try:
            import yaml
        except ModuleNotFoundError as exc:  # pragma: no cover - env-dependent
            raise PolicyError(
                "loading a policy from a YAML file requires PyYAML (pip install pyyaml)"
            ) from exc
        raw = yaml.safe_load(text)

    policy = _parse_policy(raw)

    # Resolve a relative source.path against the YAML file's directory so the policy
    # works regardless of the process's CWD (e.g. when launched by Claude Desktop).
    if policy_dir is not None and not Path(policy.source.path).is_absolute():
        resolved = str(policy_dir / policy.source.path)
        policy = dataclasses.replace(
            policy, source=dataclasses.replace(policy.source, path=resolved)
        )

    for w in lint_policy(policy, structural_schema):
        warnings.warn(w, PolicyWarning, stacklevel=2)
    return policy
