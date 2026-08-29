"""The replan loop — a plan is only judged by running it."""
import pytest

from cli import MAX_REPLANS, replan_feedback
from triage.serve.planner import QueryDAG
from conftest import dag_response


def _dag(*nodes):
    return QueryDAG.model_validate(dag_response(nodes, "t"))


def _sql(rows):    return {"kind": "sql", "rows": rows, "trace": {}}
def _docs(cites):  return {"kind": "docs", "citations": cites, "trace": {}}


def test_a_plan_that_worked_is_not_replanned():
    """Re-running a working plan to improve prose is not what a replan is for."""
    dag = _dag(("a", "sql", "q", []))
    assert replan_feedback(dag, {"a": _sql([{"n": 1}])}, {"failures": {}}) is None


def test_a_node_that_ran_and_found_nothing_triggers_a_replan():
    """The case this exists for. An empty result is not an ERROR — the SQL was valid and the
    rows were genuinely zero — so nothing treated it as a problem, and the answer came back
    as a fluent paragraph explaining that nothing was found. Often the documents did hold it
    and the plan had asked the wrong executor."""
    dag = _dag(("a", "sql", "what do the contracts say", []))
    fb = replan_feedback(dag, {"a": _sql([])}, {"failures": {}})
    assert fb and "found no rows" in fb and "what do the contracts say" in fb


def test_an_empty_document_node_counts_too():
    dag = _dag(("d", "docs", "termination clauses", []))
    fb = replan_feedback(dag, {"d": _docs([])}, {"failures": {}})
    assert fb and "no passages" in fb


def test_a_failed_node_is_reported_with_its_typed_code():
    dag = _dag(("a", "sql", "q", []))
    fb = replan_feedback(dag, {}, {"failures": {"a": {"code": "E_CAPABILITY",
                                                      "message": "no measure for cost"}}})
    assert "E_CAPABILITY" in fb and "no measure for cost" in fb


def test_one_working_node_does_not_mask_an_empty_sibling():
    """A partial answer is still worth replanning: the half that found nothing is the half
    the user asked about too."""
    dag = _dag(("a", "sql", "how many recalls", []), ("b", "docs", "their contracts", []))
    fb = replan_feedback(dag, {"a": _sql([{"n": 1}]), "b": _docs([])}, {"failures": {}})
    assert fb and "[b]" in fb and "[a]" not in fb


def test_the_loop_is_bounded_to_one_retry():
    """A second failure is a different problem, and a loop that keeps replanning spends
    money converging on nothing."""
    assert MAX_REPLANS == 1


def test_the_trigger_is_deterministic_and_uses_no_model():
    """Asking a model whether its own answer was good enough puts the judgement in the same
    place that produced it. Every case here is structural."""
    import inspect
    src = inspect.getsource(replan_feedback)
    assert "llm" not in src and "Claude" not in src
