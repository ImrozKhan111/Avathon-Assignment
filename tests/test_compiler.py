"""Golden tests for the QueryPlan -> SQL compiler.

The compiler is a pure function of the plan, which is what makes exact-string assertions
legitimate here: if the emitted SQL changes, that is a deliberate decision someone should see
in a diff, not a silent drift.
"""
import pytest
from pydantic import ValidationError

from triage.core import catalog, db
from triage.serve import compiler
from triage.serve.plan import QueryPlan
from tests.conftest import norm_sql


def test_single_metric_by_dimension_exact_sql():
    plan = QueryPlan(metrics=["shortage_count"], dimensions=["firm"], limit=10)
    sql, params, meta = compiler.compile(plan)
    assert norm_sql(sql) == norm_sql("""
        SELECT firms.name AS firm, COUNT(*) AS shortage_count
        FROM shortages
          LEFT JOIN firms ON shortages.firm_id = firms.firm_id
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
    dict(measures=[{"agg": "count"}], grain="documents", dimensions=["doc_type"]),
    dict(measures=[{"agg": "count"}], grain="chunks"),
])
def test_every_plan_compiles_and_executes(kw, con):
    """Compiling is not enough — the SQL must actually run against the real schema."""
    plan = QueryPlan(**kw)
    sql, params, _ = compiler.compile(plan)
    db.explain(sql, params, con)
    rows = db.run(sql, params, con)
    assert isinstance(rows, list)
    # every metric AND every composed measure must come back under its own alias
    for name in plan.metric_strs() + [a for _s, a in plan.measure_sql()]:
        assert not rows or name in rows[0]


def test_joins_are_left_so_a_null_fk_does_not_delete_rows():
    """The join type is derived, not chosen. Fan-out has already refused every 1:many step,
    so each surviving join is many->one from the grain and LEFT keeps exactly the grain rows.
    INNER differed in one case — a NULL FK — and was silently wrong there: a document row count
    by firm returned 6 of 20 documents, because 14 warning letters have no registrant. A
    smaller number was the only symptom."""
    con = db.connect()
    plain = QueryPlan(measures=[{"agg": "count"}], grain="documents", dimensions=["doc_type"], limit=50)
    by_firm = QueryPlan(measures=[{"agg": "count"}], grain="documents", dimensions=["doc_type", "firm"], limit=50)

    def total(plan):
        sql, params, _ = compiler.compile(plan)
        return sum(r[-1] for r in con.execute(sql, params).fetchall())

    assert total(by_firm) == total(plain), "adding a breakdown must not change the total"


def test_a_filter_on_a_joined_table_still_excludes_null_rows():
    """LEFT JOIN does not loosen filters — `WHERE firms.name = ?` rejects NULL regardless,
    so asking for one firm still excludes the unattributed documents."""
    con = db.connect()
    plan = QueryPlan(measures=[{"agg": "count"}], grain="documents", dimensions=["doc_type"],
                     filters=[{"field": "firm", "op": "like", "value": "Pfizer%"}], limit=50)
    sql, params, _ = compiler.compile(plan)
    assert "LEFT JOIN" in sql
    total = sum(r[-1] for r in con.execute(sql, params).fetchall())
    assert 0 < total < 20, "a firm filter must narrow, not return every document"


# ---------------------------------------------------------------- unmatched rows
def _unlimited(sql):
    return sql.rsplit("LIMIT", 1)[0]


def test_include_unmatched_moves_a_joined_filter_into_the_on_clause():
    """The same filter means two questions. In WHERE it drops firms with no Class I recall
    ("which firms HAVE one"); in ON it keeps them at zero ("every firm and its count"). One
    keyword, 1,001 rows of difference, and nothing in the plan distinguishes them otherwise —
    which is why it is a field rather than an inference."""
    base = dict(measures=[{"agg": "count", "column": "recalls.recall_number"}], grain="firms", dimensions=["firm"],
                filters=[{"field": "classification", "op": "=", "value": "Class I"}], limit=1000)
    kept, _, _ = compiler.compile(QueryPlan(**base, include_unmatched=True))
    dropped, _, _ = compiler.compile(QueryPlan(**base, include_unmatched=False))
    assert "ON recalls.firm_id = firms.firm_id AND recalls.classification = ?" in kept
    assert "WHERE" not in kept
    assert "WHERE recalls.classification = ?" in dropped


def test_include_unmatched_actually_returns_the_zero_rows():
    con = db.connect()
    base = dict(measures=[{"agg": "count", "column": "recalls.recall_number"}], grain="firms", dimensions=["firm"],
                filters=[{"field": "classification", "op": "=", "value": "Class I"}], limit=1000)

    def rows(flag):
        sql, params, _ = compiler.compile(QueryPlan(**base, include_unmatched=flag))
        return con.execute(_unlimited(sql), params).fetchall()

    firms = con.execute("SELECT COUNT(*) FROM firms").fetchone()[0]
    assert len(rows(True)) == firms
    assert len(rows(False)) < firms
    assert any(r[-1] == 0 for r in rows(True)), "a firm with no Class I recall must appear as 0"
    assert all(r[-1] > 0 for r in rows(False))


def test_the_fanned_out_count_is_arithmetically_exact():
    """The whole risk of allowing 1:many is a number that is quietly too big. Sum it."""
    con = db.connect()
    sql, params, _ = compiler.compile(
        QueryPlan(measures=[{"agg": "count", "column": "recalls.recall_number"}], grain="firms", dimensions=["firm"],
                  include_unmatched=True, limit=1000))
    got = sum(r[-1] for r in con.execute(_unlimited(sql), params))
    truth = con.execute("SELECT COUNT(*) FROM recalls WHERE firm_id IS NOT NULL").fetchone()[0]
    assert got == truth


def test_on_clause_parameters_bind_before_where_parameters():
    """ON is emitted before WHERE and SQLite binds positionally, so params are collected in
    emission order, not plan order. Get this wrong and the values land in the wrong columns —
    still valid SQL, still a plausible answer."""
    con = db.connect()
    plan = QueryPlan(
        measures=[{"agg": "count", "column": "recalls.recall_number"}], grain="firms", dimensions=["firm"],
        filters=[{"field": "classification", "op": "=", "value": "Class I"},
                 {"field": "is_registrant", "op": "=", "value": 1}],
        include_unmatched=True, limit=1000)
    sql, params, _ = compiler.compile(plan)
    assert params == ["Class I", 1], "the ON-clause value must be bound first"
    rows = con.execute(_unlimited(sql), params).fetchall()
    registrants = con.execute("SELECT COUNT(*) FROM firms WHERE is_registrant = 1").fetchone()[0]
    assert len(rows) == registrants


def test_a_composed_measure_orders_by_itself_without_being_named():
    """`order_by` is a closed enum of metric and dimension names, and a composed measure has
    no name until the compiler derives one — putting ~400 possible aliases in the schema to
    fix that would cost more than it buys. So an empty order_by ranks by the first measure,
    which is what a ranking asks for anyway."""
    sql, _params, _ = compiler.compile(QueryPlan(
        measures=[{"agg": "count", "column": "recalls.recall_number"}], grain="firms",
        dimensions=["firm"], order_by=None, limit=5))
    assert "ORDER BY count_recall_number DESC" in sql


# ---------------------------------------------------------------- bounds and joins
def test_every_query_carries_a_limit_even_when_the_plan_does_not_ask():
    """There is no unbounded read. A plan that says nothing about size still gets one, so a
    question that happens to match a million rows cannot drag them all back."""
    sql, _p, _m = compiler.compile(QueryPlan(metrics=["recall_count"]))
    assert sql.strip().endswith(f"LIMIT {catalog.DEFAULT_LIMIT}")


def test_the_ceiling_clamps_rather_than_refuses():
    """A model asking for 99999 meant "all of them". Clamping answers that question with as
    many as we will return; refusing answers it with an error, which is worse and no safer."""
    from triage.serve.sql_agent import WireQueryPlan
    from conftest import wire_plan
    plan = WireQueryPlan.model_validate(
        wire_plan(["recall_count"], limit=99999)).to_query_plan()
    assert plan.limit == catalog.MAX_LIMIT
    assert WireQueryPlan.model_validate(
        wire_plan(["recall_count"], limit=0)).to_query_plan().limit == 1


def test_the_bounds_have_one_definition():
    """These were two magic 1000s — one in the plan's field, one in the wire clamp. That is
    the shape of thing that drifts and then disagrees about what is legal."""
    import triage.serve.plan as plan_mod
    assert plan_mod.QueryPlan.model_fields["limit"].default == catalog.DEFAULT_LIMIT


def test_no_join_is_ever_written_without_a_condition():
    """A cross join multiplies two tables together and still returns a number, and that
    number looks exactly like an answer. Every join here comes from a declared foreign key,
    so each one carries an ON — asserted rather than assumed, because the failure is silent."""
    import re
    for kw in (dict(metrics=["shortage_count"], dimensions=["firm"]),
               dict(metrics=["recall_count"], dimensions=["firm", "classification"]),
               dict(measures=[{"agg": "count", "column": "recalls.recall_number"}],
                    grain="firms", dimensions=["firm"])):
        sql, _p, _m = compiler.compile(QueryPlan(**kw))
        for line in sql.splitlines():
            if "JOIN" in line:
                assert re.search(r"\bON\s+\w+\.\w+\s*=\s*\w+\.\w+", line), line
        assert ", " not in sql.split("FROM", 1)[1].split("WHERE")[0].split("GROUP")[0]


def test_an_unrelatable_table_is_refused_not_cross_joined():
    """The other half: when no key relates the tables, the answer is a refusal. Gluing them
    together would produce rows nobody asked for and a total nobody could check."""
    from triage.core.errors import SemanticError
    with pytest.raises(SemanticError):
        compiler.compile(QueryPlan(metrics=["recall_count"], dimensions=["doc_type"]))
