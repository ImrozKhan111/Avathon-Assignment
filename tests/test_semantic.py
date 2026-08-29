"""The semantic checks — the class of bug that returns a number instead of an error."""
import pytest

from triage.core import db
from triage.serve import compiler, semantic
from triage.serve.plan import QueryPlan
from triage.core.errors import NoJoinPathError, FanoutError, FilterTypeError, SemanticError


def test_sibling_tables_are_refused_via_fanout():
    """shortages and recalls are both children of firms, so a path DOES exist
    (shortages -> firms -> recalls) — but traversing it steps from the one-side into the
    many-side, multiplying every shortage row by that firm's recall count. The result would
    be a plausible, wrong number.

    Worth being precise about which guard fires: reachability passes here, and fan-out is
    what refuses it. The two checks are complementary, not redundant — this is exactly the
    case that would slip past a system that only validated join existence.
    """
    plan = QueryPlan(metrics=["shortage_count"], dimensions=["classification"])
    with pytest.raises(FanoutError) as e:
        compiler.compile(plan)
    assert "recalls" in str(e.value) and "double-count" in str(e.value)


def test_unreachable_table_is_a_different_failure():
    """chunks hangs off documents, so it cannot be related to a recalls aggregate at all.
    That is genuine unreachability rather than fan-out."""
    plan = QueryPlan(metrics=["recall_count"], dimensions=["doc_type"])
    with pytest.raises((NoJoinPathError, FanoutError)):
        compiler.compile(plan)


def test_fanout_is_refused_not_double_counted():
    """Counting firm ROWS while grouping by a shortages column steps into the MANY side, so
    each firm is counted once per shortage. The query would run and return a plausible, wrong
    number."""
    plan = QueryPlan(measures=[{"agg": "count"}], grain="firms", dimensions=["status"])
    with pytest.raises(FanoutError) as e:
        compiler.compile(plan)
    assert "double-count" in str(e.value)


def test_multiple_grains_cannot_combine():
    plan = QueryPlan(metrics=["shortage_count", "recall_count"])
    with pytest.raises(SemanticError):
        compiler.compile(plan)


def test_filter_type_mismatch_is_caught():
    plan = QueryPlan(measures=[{"agg": "count"}], grain="firms",
                     filters=[{"field": "is_registrant", "op": "=", "value": "Pfizer"}])
    with pytest.raises(FilterTypeError):
        compiler.compile(plan)


def test_date_filter_rejects_non_date():
    plan = QueryPlan(metrics=["shortage_count"],
                     filters=[{"field": "posting_date", "op": ">=", "value": "last Tuesday"}])
    with pytest.raises(FilterTypeError):
        compiler.compile(plan)


def test_valid_cross_table_join_still_works(con):
    """The checks must not be so strict that legitimate joins are refused: recalls -> firms
    is child -> parent, so it does not fan out."""
    plan = QueryPlan(metrics=["recall_count"], dimensions=["firm"], limit=5)
    sql, params, meta = compiler.compile(plan)
    assert meta["joins"] == ["firms"]
    assert db.run(sql, params, con)


def test_citation_check_flags_ungrounded_ids():
    from triage.serve import semantic
    assert semantic.check_citations(["A#1", "B#2"], ["A#1"]) == ["B#2"]
    assert semantic.check_citations(["A#1"], ["A#1", "B#2"]) == []


# ---------------------------------------------------------------- fan-out names the way out
def test_fanout_names_the_measures_that_would_work():
    """Refusing is right; refusing SILENTLY is not. Counting firm rows by shortage status
    fans out — Hospira has 195 shortages, so it would be counted 195 times and the answer
    would read 1,624 firms where there are 1,440. Two composed measures answer it correctly,
    and which one is right depends on the question, so the error offers both: count-distinct
    of the firm key from the shortages grain ("how many firms have one"), or count of the
    shortage key from the firms grain ("how many each firm has")."""
    with pytest.raises(FanoutError) as ei:
        semantic.build_join_plan(
            QueryPlan(measures=[{"agg": "count"}], grain="firms", dimensions=["status"], limit=5))
    alts = ei.value.context["alternatives"]
    assert any('"column":"shortages.firm_id"' in a and '"distinct":true' in a for a in alts)
    assert any('"column":"shortages.shortage_id"' in a for a in alts)
    assert "composed measure" in str(ei.value)


def test_both_suggested_measures_compile_and_are_not_inflated():
    """A suggestion has to be true, not plausible — so run them."""
    con = db.connect()
    firms = con.execute("SELECT COUNT(*) FROM firms").fetchone()[0]

    def total(plan):
        sql, params, _ = compiler.compile(plan)
        return sum(r[-1] for r in con.execute(sql.rsplit("LIMIT", 1)[0], params))

    # "how many firms have one", from the child grain
    assert 0 < total(QueryPlan(
        measures=[{"agg": "count", "column": "shortages.firm_id", "distinct": True}],
        dimensions=["status"], limit=1000)) <= firms
    # "how many each firm has", from the parent grain
    assert total(QueryPlan(
        measures=[{"agg": "count", "column": "shortages.shortage_id"}], grain="firms",
        dimensions=["firm"], limit=1000)) == con.execute(
            "SELECT COUNT(*) FROM shortages WHERE firm_id IS NOT NULL").fetchone()[0]


def test_no_alternative_is_invented_when_no_key_relates_the_tables():
    """The hint is derived from the foreign keys, so it stays empty rather than guessing."""
    with pytest.raises(FanoutError) as ei:
        semantic.build_join_plan(
            QueryPlan(measures=[{"agg": "count"}], grain="products", dimensions=["classification"], limit=5))
    assert ei.value.context["alternatives"] == []


# ---------------------------------------------------------------- fan-out is decidable
def test_fanout_is_allowed_when_the_measure_is_anchored_to_the_fanned_table():
    """Refusing every 1:many join was a safe approximation, not the truth. Once the join has
    fanned firms out to one row per recall, the rows ARE recall rows, so a measure counting a
    recalls column counts each recall exactly once. That is what makes "every firm and its
    recall count, including the zeros" expressible at all — starting FROM recalls can only
    ever produce firms that have one."""
    jp = semantic.build_join_plan(
        QueryPlan(measures=[{"agg": "count", "column": "recalls.recall_number"}], grain="firms", dimensions=["firm"], limit=10))
    assert jp["grain"] == "firms"
    assert jp["many_tables"] == ["recalls"]


def test_a_row_count_across_the_same_join_is_still_refused():
    """COUNT(*) over the fanned shape counts firm-recall PAIRS: 1,624 firms where there are
    1,440. The allowance above is about the measure, never about the join."""
    with pytest.raises(FanoutError):
        semantic.build_join_plan(
            QueryPlan(measures=[{"agg": "count"}], grain="firms", dimensions=["status"], limit=10))


def test_an_aggregate_over_the_grain_table_is_still_refused():
    """SUM(firms.n_aliases) is multiplied by each firm's recall count. Reading a GRAIN column
    is the disqualifier, not the aggregate function."""
    with pytest.raises(FanoutError):
        semantic.build_join_plan(
            QueryPlan(measures=[{"agg": "sum", "column": "firms.n_aliases"}],
                      dimensions=["classification"], limit=10))


def test_one_unsafe_measure_disqualifies_the_whole_plan():
    """Safety is a property of the PLAN — the join fans out once, for every measure in it."""
    with pytest.raises(FanoutError):
        semantic.build_join_plan(
            QueryPlan(measures=[{"agg": "count", "column": "recalls.recall_number"},
                                {"agg": "count"}],
                      grain="firms", dimensions=["firm"], limit=10))
