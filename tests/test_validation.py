"""Trust-boundary tests: adversarial ASTs are fed to the validator directly, bypassing
any compiler, and each must be rejected by the right rule. The clean queries must pass.
These encode the threat-model adversary as executable checks."""

from __future__ import annotations

from engine.ast import AvgQuery, CountQuery, Filter, HistogramQuery, SumQuery
from engine.schema import ColumnSpec, Schema
from validation.policy import ValidationConfig
from validation.result import Accepted, Rejected, Rule
from validation.validator import Validator

SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
        "hours_per_week": ColumnSpec("hours_per_week", "numeric", value_range=(0.0, 80.0)),
        "balance": ColumnSpec("balance", "numeric", value_range=None),  # no range
        "sex": ColumnSpec("sex", "categorical", categories=("Male", "Female")),
    }
)


def _validator(config: ValidationConfig | None = None) -> Validator:
    return Validator(SCHEMA, config or ValidationConfig())


# A schema where the owner restricts operations per column: `spend` carries a declared
# range (so it clamps fine) but is published for filtering/counting only, and `city` is a
# categorical the owner does not want broken down. The declared `ops` is the authority.
OPS_SCHEMA = Schema(
    columns={
        "spend": ColumnSpec(
            "spend", "numeric", value_range=(0.0, 1000.0), ops=("count", "filter")
        ),
        "salary": ColumnSpec(
            "salary", "numeric", value_range=(0.0, 500.0), ops=("count", "sum", "avg", "filter")
        ),
        "city": ColumnSpec(
            "city", "categorical", categories=("A", "B"), ops=("count", "filter")
        ),
    }
)


def _ops_validator() -> Validator:
    return Validator(OPS_SCHEMA, ValidationConfig())


# --- accept paths ------------------------------------------------------------------


def test_accepts_clean_count() -> None:
    r = _validator().validate(CountQuery())
    assert isinstance(r, Accepted)
    assert r.query == CountQuery()


def test_accepts_sum_and_avg_with_range() -> None:
    assert isinstance(_validator().validate(SumQuery(column="age")), Accepted)
    assert isinstance(_validator().validate(AvgQuery(column="age")), Accepted)


def test_accepts_histogram_on_categorical() -> None:
    assert isinstance(_validator().validate(HistogramQuery(group_by="sex")), Accepted)


def test_accepts_equality_on_categorical_and_range_on_numeric() -> None:
    q = CountQuery(filters=(Filter("sex", "==", "Male"), Filter("age", ">", 50)))
    assert isinstance(_validator().validate(q), Accepted)


# --- per-column operation allowlist (owner authority over the LLM) -----------------


def test_rejects_sum_on_op_restricted_column() -> None:
    # `spend` has a range (clamping would work), but the owner withheld `sum`. An
    # adversarial compiler emitting SUM(spend) must be refused by the trust boundary,
    # not merely un-advertised by schema generation.
    r = _ops_validator().validate(SumQuery(column="spend"))
    assert isinstance(r, Rejected) and r.rule is Rule.OPERATION_NOT_ALLOWED


def test_rejects_avg_on_op_restricted_column() -> None:
    r = _ops_validator().validate(AvgQuery(column="spend"))
    assert isinstance(r, Rejected) and r.rule is Rule.OPERATION_NOT_ALLOWED


def test_rejects_histogram_on_op_restricted_column() -> None:
    r = _ops_validator().validate(HistogramQuery(group_by="city"))
    assert isinstance(r, Rejected) and r.rule is Rule.OPERATION_NOT_ALLOWED


def test_allows_operations_the_owner_permitted() -> None:
    assert isinstance(_ops_validator().validate(SumQuery(column="salary")), Accepted)
    assert isinstance(_ops_validator().validate(AvgQuery(column="salary")), Accepted)
    assert isinstance(_ops_validator().validate(CountQuery()), Accepted)


def test_unrestricted_ops_none_still_allows_everything() -> None:
    # ops=None on the module SCHEMA means no per-column restriction: unchanged behavior.
    assert isinstance(_validator().validate(SumQuery(column="age")), Accepted)


# --- rejections --------------------------------------------------------------------


def test_rejects_unpublished_aggregate_column() -> None:
    r = _validator().validate(SumQuery(column="ssn"))
    assert isinstance(r, Rejected) and r.rule is Rule.COLUMN_ALLOWLIST


def test_rejects_unpublished_filter_column() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("ssn", "==", "x"),)))
    assert isinstance(r, Rejected) and r.rule is Rule.COLUMN_ALLOWLIST


def test_rejects_unpublished_groupby_column() -> None:
    r = _validator().validate(HistogramQuery(group_by="zipcode"))
    assert isinstance(r, Rejected) and r.rule is Rule.COLUMN_ALLOWLIST


def test_rejects_sum_without_declared_range() -> None:
    r = _validator().validate(SumQuery(column="balance"))
    assert isinstance(r, Rejected) and r.rule is Rule.DECLARED_RANGE


def test_rejects_avg_without_declared_range() -> None:
    r = _validator().validate(AvgQuery(column="balance"))
    assert isinstance(r, Rejected) and r.rule is Rule.DECLARED_RANGE


def test_rejects_histogram_on_numeric_column() -> None:
    # A near-unique / non-categorical group key is a per-row backdoor.
    r = _validator().validate(HistogramQuery(group_by="age"))
    assert isinstance(r, Rejected) and r.rule is Rule.GROUP_CARDINALITY


def test_rejects_histogram_exceeding_max_groups() -> None:
    r = _validator(ValidationConfig(max_groups=1)).validate(HistogramQuery(group_by="sex"))
    assert isinstance(r, Rejected) and r.rule is Rule.GROUP_CARDINALITY


def test_rejects_numeric_equality_filter() -> None:
    # Point-narrowing on a numeric column is a disguised row lookup.
    r = _validator().validate(CountQuery(filters=(Filter("age", "==", 37),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_range_op_on_categorical() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("sex", "<", "Male"),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_too_many_filters() -> None:
    fs = (
        Filter("sex", "==", "Male"),
        Filter("age", ">", 30),
        Filter("age", "<", 60),
        Filter("hours_per_week", ">", 20),
    )
    r = _validator(ValidationConfig(max_filters=3)).validate(CountQuery(filters=fs))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_unsupported_operator() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("age", "LIKE", "3%"),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


# --- window narrowing: range-filter pairs must not reconstruct a point lookup --------
# age is declared [17, 90], span 73; the default min_window_fraction of 0.05 requires a
# window of at least 3.65.


def test_rejects_point_window_built_from_range_pair() -> None:
    # >= 37 AND <= 37 is equality on a numeric column wearing range operators.
    q = CountQuery(filters=(Filter("age", ">=", 37), Filter("age", "<=", 37)))
    r = _validator().validate(q)
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_narrow_window() -> None:
    q = CountQuery(filters=(Filter("age", ">=", 50), Filter("age", "<=", 52)))
    r = _validator().validate(q)
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_narrow_one_sided_tail() -> None:
    # A single bound can narrow too: >= 89 leaves a window of 1 against the declared max.
    r = _validator().validate(CountQuery(filters=(Filter("age", ">=", 89),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_empty_window() -> None:
    q = CountQuery(filters=(Filter("age", ">=", 60), Filter("age", "<=", 50)))
    r = _validator().validate(q)
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_accepts_wide_window() -> None:
    q = CountQuery(filters=(Filter("age", ">", 30), Filter("age", "<", 60)))
    assert isinstance(_validator().validate(q), Accepted)


def test_rejects_range_filter_on_column_without_declared_range() -> None:
    # Without a declared span the window's narrowness is unassessable, so a tight
    # window on such a column would be an unclosable bypass. Reject.
    r = _validator().validate(CountQuery(filters=(Filter("balance", ">", 1000),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


# --- filter value hygiene -------------------------------------------------------------


def test_rejects_non_numeric_range_value() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("age", ">", "abc"),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_non_finite_range_value() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        r = _validator().validate(CountQuery(filters=(Filter("age", ">", bad),)))
        assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_bool_range_value() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("age", ">", True),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_equality_value_outside_declared_domain() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("sex", "==", "Purple"),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


def test_rejects_non_string_equality_value() -> None:
    r = _validator().validate(CountQuery(filters=(Filter("sex", "==", 5),)))
    assert isinstance(r, Rejected) and r.rule is Rule.FILTER_NARROWING


# --- kind confusion: a misconfigured schema must not widen the query surface ---------
# These pass against the existing kind checks in engine.sensitivity; they are
# regression tests encoding the adversarial case, not red-first tests.

MISCONFIGURED = Schema(
    columns={
        "colour": ColumnSpec(
            "colour", "categorical", value_range=(0.0, 1.0), categories=("red", "blue")
        ),
        "score": ColumnSpec(
            "score", "numeric", value_range=(0.0, 10.0), categories=("low", "high")
        ),
    }
)


def test_rejects_sum_over_categorical_even_with_declared_range() -> None:
    r = Validator(MISCONFIGURED).validate(SumQuery(column="colour"))
    assert isinstance(r, Rejected) and r.rule is Rule.DECLARED_RANGE


def test_rejects_histogram_over_numeric_even_with_declared_categories() -> None:
    r = Validator(MISCONFIGURED).validate(HistogramQuery(group_by="score"))
    assert isinstance(r, Rejected) and r.rule is Rule.GROUP_CARDINALITY
