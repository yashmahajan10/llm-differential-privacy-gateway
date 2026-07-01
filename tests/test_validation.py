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
