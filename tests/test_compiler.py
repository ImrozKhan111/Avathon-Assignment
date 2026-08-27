"""Golden tests for the deterministic compiler — plan in, exact SQL out. Milliseconds, offline.

An LLM-writes-SQL system cannot have these: its output isn't deterministic. Ours can, and that
is evidence FOR the architecture, not just hygiene.
"""
from triage.plan import QueryPlan
from triage import compiler, db
from tests.conftest import norm_sql


def test_single_metric_by_dimension_exact_sql():
    plan = QueryPlan(metrics=["on_time_rate", "shipment_count"], dimensions=["supplier"],
                     order_by="on_time_rate", descending=False, limit=3)
    sql, params, meta = compiler.compile(plan)
    assert norm_sql(sql) == norm_sql("""
        SELECT suppliers.short_name AS supplier,
               AVG(shipments.on_time) AS on_time_rate,
               COUNT(*) AS shipment_count
        FROM shipments
          JOIN purchase_orders ON shipments.po_id = purchase_orders.po_id
          JOIN suppliers ON purchase_orders.supplier_id = suppliers.supplier_id
        GROUP BY suppliers.short_name
        ORDER BY on_time_rate ASC
        LIMIT 3""")
    assert params == []
    assert meta["grain"] == "shipments"


def test_filter_is_parameterised_not_inlined():
    plan = QueryPlan(metrics=["on_time_rate"], dimensions=["quarter"],
                     filters=[{"field": "country", "op": "=", "value": "IN"}])
    sql, params, _ = compiler.compile(plan)
    assert "suppliers.country = ?" in norm_sql(sql)     # value never inlined → no injection
    assert params == ["IN"]


def test_in_operator_expands_placeholders():
    plan = QueryPlan(metrics=["shipment_count"],
                     filters=[{"field": "reliability_tier", "op": "in", "value": ["A", "B"]}])
    sql, params, _ = compiler.compile(plan)
    assert "IN (?, ?)" in norm_sql(sql)
    assert params == ["A", "B"]


def test_compound_key_join_is_safe_and_used():
    # total_spend needs unit_price via a 1:1 compound join — must compile (no fan-out)
    plan = QueryPlan(metrics=["total_spend"], dimensions=["supplier"], limit=5)
    sql, _, meta = compiler.compile(plan)
    assert "supplier_materials" in meta["joins"]
    assert "purchase_orders.material_id = supplier_materials.material_id" in norm_sql(sql)


def test_compiles_and_executes_with_correct_shape():
    plan = QueryPlan(metrics=["on_time_rate", "shipment_count"], dimensions=["reliability_tier"],
                     order_by="reliability_tier", descending=False)
    sql, params, _ = compiler.compile(plan)
    rows = db.run(sql, params)
    assert {r["reliability_tier"] for r in rows} == {"A", "B", "C"}
    # sanity: healthy tier A is far more on-time than tier C (ground truth from the generator)
    by = {r["reliability_tier"]: r["on_time_rate"] for r in rows}
    assert by["A"] > by["C"]


def test_query_always_compiles_dry_run():
    # query validity should be 100% by construction — EXPLAIN never errors on a compiled plan
    for plan in [
        QueryPlan(metrics=["po_count"], dimensions=["country"]),
        QueryPlan(metrics=["avg_days_late"], dimensions=["quarter"]),
        QueryPlan(metrics=["avg_days_of_supply"], dimensions=["material_type"]),
    ]:
        sql, params, _ = compiler.compile(plan)
        assert db.explain(sql, params)          # returns a non-empty query plan, no exception
