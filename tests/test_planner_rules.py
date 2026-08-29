"""The planner and router — both derived from the catalogue and the corpus, not hand-listed.

These tests pin the behaviours that hand-written keyword tables used to provide, so the
derived versions cannot silently regress to being worse than what they replaced.
"""
import os

import pytest

from triage import catalog, compiler, db
from triage.planner_rules import (route, plan_from_text, structured_evidence,
                                  metric_conditions, _condition_met, _stem)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- routing
# The router is fed the gate's SUBQUESTIONS, which are now produced by a model call. These
# tests supply that list directly rather than going through the gate: the router's job is to
# classify already-reframed, already-decomposed questions, and coupling its tests to a
# network call would measure the wrong component and stop the suite being offline. How well
# the gate decomposes is scored in `eval/run_gate.py`.
@pytest.mark.parametrize("subquestions,expected", [
    (["which firms have the most drug shortages"], "structured"),
    (["how many shortages does Hospira have"], "structured"),
    (["Class I recalls by firm"], "structured"),
    (["recalls by state"], "structured"),
    (["what is the remedy if a supplier delivers late"], "documents"),
    (["termination for material breach cure period"], "documents"),
    (["what does the contract say about force majeure"], "documents"),
    (["how many shortages does Hospira have",
      "what does Hospira's contract say about termination"], "both"),
])
def test_routing(subquestions, expected, con):
    assert route(subquestions, con) == expected


def test_both_is_derived_from_clause_structure():
    """'both' is not a confidence fudge — it is what you get when one clause asks for an
    aggregate and another asks for text."""
    parts = ["how many shortages does Hospira have",
             "what does Hospira's contract say about termination"]
    assert structured_evidence(parts[0]) and not structured_evidence(parts[1])


def test_two_aggregate_clauses_do_not_become_both(con):
    parts = ["which firms have the most shortages",
             "how many recalls did Hospira have"]
    assert route(parts, con) == "structured"


# ---------------------------------------------------------------- metric selection
def test_conditional_metrics_come_from_their_own_sql():
    """The condition is read out of the compiled SQL, so it can never drift from what the
    metric actually filters on."""
    assert metric_conditions("class_i_recall_count") == ["class i"]
    assert metric_conditions("current_shortage_count") == ["current"]
    assert metric_conditions("shortage_count") == []


def test_conditional_metric_requires_its_condition_to_be_named():
    """Description similarity alone picked specialisations far too eagerly: 'which firms
    have the most drug shortages' selected `discontinued_count`, whose description is
    'shortage records where the product is being discontinued'. Gating on the SQL literal
    is what stops that."""
    assert not _condition_met("discontinued_count", "which firms have the most shortages")
    assert _condition_met("discontinued_count", "which products are being discontinued")
    assert _condition_met("class_i_recall_count", "Class I recalls by firm")
    assert not _condition_met("class_i_recall_count", "recalls by firm")


@pytest.mark.parametrize("question,metric,dimension", [
    ("which firms have the most drug shortages", "shortage_count", "firm"),
    ("what reasons does FDA give for shortages", "shortage_count", "shortage_reason"),
    ("Class I recalls by firm", "class_i_recall_count", "firm"),
    ("shortages by therapeutic category", "shortage_count", "therapeutic_category"),
    ("recalls by state", "recall_count", "state"),
])
def test_plan_picks_the_right_metric_and_grouping(question, metric, dimension, con):
    plan, _ = plan_from_text(question, con)
    assert metric in plan.metric_strs()
    assert dimension in plan.dimensions


def test_plain_count_question_gets_no_grouping(con):
    """'How many shortages does Hospira have' wants one number. Scoring dimensions by
    similarity regardless of intent produced a spurious GROUP BY status."""
    plan, _ = plan_from_text("how many shortages does Hospira have", con)
    assert plan.dimensions == []
    assert [f.value for f in plan.filters] == ["FIRM-hospira-inc"]


def test_degenerate_distinct_metric_is_dropped(con):
    """COUNT(DISTINCT firm) grouped BY firm is a column of 1s."""
    plan, trace = plan_from_text("which firms have the most drug shortages", con)
    assert "distinct_firm_count" not in plan.metric_strs()
    assert "distinct_firm_count" in trace["detected"]["dropped_degenerate"]


def test_stemmer_matches_question_plural_to_catalogue_singular():
    """Without this the matcher scored a literal 0.0 for 'shortages by therapeutic
    category' — every description says 'shortage'. An 'es' rule over-strips to 'shortag'."""
    assert _stem("shortages") == _stem("shortage") == "shortage"
    assert _stem("recalls") == "recall"
    assert _stem("companies") == "company"


# ---------------------------------------------------------------- end to end
@pytest.mark.parametrize("question", [
    "which firms have the most drug shortages",
    "Class I recalls by firm",
    "shortages by therapeutic category",
    "how many shortages does Hospira have",
    "recalls by state",
])
def test_planned_queries_compile_and_run(question, con):
    plan, _ = plan_from_text(question, con)
    sql, params, _ = compiler.compile(plan)
    db.explain(sql, params, con)
    assert isinstance(db.run(sql, params, con), list)


def test_new_catalogue_metric_is_reachable_without_touching_the_planner():
    """The payoff of scoring against the catalogue's own descriptions: adding a metric makes
    it answerable immediately. There is no second keyword table to keep in sync."""
    from triage.planner_rules import _metric_matcher
    catalog.METRICS["mothballed_count"] = {
        "grain": "shortages", "sql": "COUNT(*)",
        "desc": "records describing mothballed sterile ampoule production"}
    try:
        scored = dict(_metric_matcher().score("how many mothballed ampoule records"))
        assert scored["mothballed_count"] > 0
    finally:
        del catalog.METRICS["mothballed_count"]
