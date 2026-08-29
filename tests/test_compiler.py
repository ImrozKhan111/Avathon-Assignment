"""Golden tests for the QueryPlan -> SQL compiler.

The compiler is a pure function of the plan, which is what makes exact-string assertions
legitimate here: if the emitted SQL changes, that is a deliberate decision someone should see
in a diff, not a silent drift.
"""
import pytest
from pydantic import ValidationError

from triage import compiler, db
from triage.plan import QueryPlan
from tests.conftest import norm_sql


def test_single_metric_by_dimension_exact_sql():
    plan = QueryPlan(metrics=["shortage_count"], dimensions=["firm"], limit=10)
    sql, params, meta = compiler.compile(plan)
    assert norm_sql(sql) == norm_sql("""
        SELECT firms.name AS firm, COUNT(*) AS shortage_count
        FROM shortages
          JOIN firms ON shortages.firm_id = firms.firm_id
        GROUP BY firms.name
        ORDER BY shortage_count DESC
        LIMIT 10""")
    assert params == []
    assert meta["grain"] == "shortages" and meta["joins"] == ["firms"]


def test_filter_is_parameterised_not_inlined():
    plan = QueryPlan(metrics=["shortage_count"],
                     filters=[{"field": "firm", "op": "=", "value": "Pfizer Inc.'; DROP TABLE--"}])
    sql, params, _ = compiler.compile(plan)
    assert "DROP TABLE" not in sql
    assert "firms.name = ?" in sql
    assert params == ["Pfizer Inc.'; DROP TABLE--"]


def test_in_operator_expands_placeholders():
    plan = QueryPlan(metrics=["recall_count"],
                     filters=[{"field": "classification", "op": "in",
                               "value": ["Class I", "Class II"]}])
    sql, params, _ = compiler.compile(plan)
    assert "recalls.classification IN (?, ?)" in sql
    assert params == ["Class I", "Class II"]


def test_expression_dimension_resolves_to_its_table():
    """posting_year is substr(shortages.initial_posting_date,...), not a plain column. The
    join planner must still see that it belongs to `shortages`."""
    plan = QueryPlan(metrics=["shortage_count"], dimensions=["posting_year"])
    sql, _, meta = compiler.compile(plan)
    assert meta["grain"] == "shortages"
    assert "substr(shortages.initial_posting_date, 1, 4) AS posting_year" in sql


def test_hallucinated_metric_fails_at_parse_time_not_runtime():
    """The catalogue is closed over the type, so an invented metric is a ValidationError
    before the compiler is ever reached."""
    with pytest.raises(ValidationError):
        QueryPlan(metrics=["profit_margin"])


def test_unknown_filter_field_reports_near_misses():
    with pytest.raises(ValidationError) as e:
        QueryPlan(metrics=["shortage_count"],
                  filters=[{"field": "compnay", "op": "=", "value": "x"}])
    assert "unknown filter field" in str(e.value)


@pytest.mark.parametrize("kw", [
    dict(metrics=["shortage_count"], dimensions=["firm"]),
    dict(metrics=["current_shortage_count"], dimensions=["drug"]),
    dict(metrics=["recall_count", "class_i_recall_count"], dimensions=["classification"]),
    dict(metrics=["shortage_count"], dimensions=["posting_year"]),
    dict(metrics=["document_count"], dimensions=["doc_type"]),
    dict(metrics=["chunk_count"]),
])
def test_every_plan_compiles_and_executes(kw, con):
    """Compiling is not enough — the SQL must actually run against the real schema."""
    sql, params, _ = compiler.compile(QueryPlan(**kw))
    db.explain(sql, params, con)
    rows = db.run(sql, params, con)
    assert isinstance(rows, list)
    for m in kw["metrics"]:
        assert not rows or m in rows[0]
