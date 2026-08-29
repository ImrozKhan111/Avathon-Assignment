"""The planner — one question into a typed dependency DAG.

What is tested here is the STRUCTURE the executor is entitled to assume: unique ids, no
dangling edges, no cycles, and correct wave assignment. Those are guarantees, not
judgements, so they belong offline. Whether Claude draws the right edge for a given question
is a measurement and lives in the eval.
"""
import pytest

from triage.serve.planner import MAX_NODES, Planner, PlanNode, QueryDAG, topological_order
from triage.core.errors import PlanningError, TransientError

from conftest import ScriptedLLM, dag_response


def _dag(*nodes, notes="n"):
    return QueryDAG.model_validate(dag_response(nodes, notes))


# ---------------------------------------------------------------- structure
def test_independent_nodes_share_one_wave():
    """No edge between them means the planner asserted they are independent, so they run
    concurrently. This is the whole latency argument for the DAG."""
    d = _dag(("a", "sql", "how many recalls", []), ("b", "docs", "what does it say", []))
    assert [[n.id for n in w] for w in d.levels()] == [["a", "b"]]


def test_a_dependency_puts_nodes_in_separate_waves():
    d = _dag(("top", "sql", "which firms", []), ("terms", "docs", "their contracts", ["top"]))
    assert [[n.id for n in w] for w in d.levels()] == [["top"], ["terms"]]


def test_a_diamond_collapses_to_three_waves():
    d = _dag(("a", "sql", "q", []), ("b", "sql", "q", ["a"]),
             ("c", "docs", "q", ["a"]), ("d", "docs", "q", ["b", "c"]))
    levels = [sorted(n.id for n in w) for w in d.levels()]
    assert levels == [["a"], ["b", "c"], ["d"]]


def test_a_cycle_is_refused():
    """Not a nicety: a cycle makes the executor's walk never terminate, and no prompt
    instruction can guarantee a model never emits one."""
    with pytest.raises(ValueError, match="cycle"):
        _dag(("a", "sql", "q", ["b"]), ("b", "sql", "q", ["a"]))


def test_self_dependency_is_refused():
    with pytest.raises(ValueError, match="itself"):
        _dag(("a", "sql", "q", ["a"]))


def test_dangling_edge_is_refused():
    with pytest.raises(ValueError, match="unknown node"):
        _dag(("a", "sql", "q", ["ghost"]))


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError, match="unique"):
        _dag(("a", "sql", "q", []), ("a", "docs", "q", []))


def test_empty_plan_is_refused():
    with pytest.raises(ValueError, match="at least one node"):
        QueryDAG.model_validate({"nodes": [], "notes": ""})


def test_plan_size_is_bounded():
    nodes = [(f"n{i}", "sql", "q", []) for i in range(MAX_NODES + 1)]
    with pytest.raises(ValueError, match="may not exceed"):
        _dag(*nodes)


def test_only_two_executors_exist():
    """`kind` is closed. A third executor is a change to this system, not something a model
    may invent at runtime."""
    with pytest.raises(ValueError):
        _dag(("a", "python", "q", []))


def test_topological_order_returns_none_on_a_cycle_rather_than_raising():
    a = PlanNode(id="a", kind="sql", question="q", depends_on=["b"])
    b = PlanNode(id="b", kind="sql", question="q", depends_on=["a"])
    assert topological_order([a, b]) is None


def test_topological_order_is_stable():
    """Ties break on emission order, so the same plan always runs the same way and two
    traces are comparable."""
    d = _dag(("x", "sql", "q", []), ("y", "sql", "q", []), ("z", "sql", "q", []))
    assert [n.id for n in topological_order(d.nodes)] == ["x", "y", "z"]


# ---------------------------------------------------------------- the planner node
def test_planner_returns_the_dag_and_a_trace():
    llm = ScriptedLLM(dag_response([("a", "sql", "how many recalls", [])], "single node"))
    dag, trace = Planner(llm).plan("how many recalls does Hospira have", ["Hospira"])
    assert [n.id for n in dag.nodes] == ["a"]
    assert trace["levels"] == [["a"]] and trace["notes"] == "single node"


def test_mentions_reach_the_prompt_but_are_not_resolved():
    llm = ScriptedLLM(dag_response([("a", "sql", "q", [])]))
    Planner(llm).plan("how many shortages does Hospira have", ["Hospira"])
    assert "Hospira" in llm.calls[0]["payload"]


def test_planner_prompt_carries_no_catalogue():
    """The boundary that keeps this node cheap and stable: adding a metric to `catalog.py`
    must not change the planner's prompt. If a metric name leaks in here, every catalogue
    edit invalidates the planner's cache and its behaviour drifts for no reason."""
    llm = ScriptedLLM(dag_response([("a", "sql", "q", [])]))
    Planner(llm).plan("which firms have the most shortages", [])
    sent = llm.calls[0]["system"] + llm.calls[0]["payload"]
    for leaked in ("class_i_recall_count", "shortage_count", "firms.name", "therapeutic_category"):
        assert leaked not in sent


def test_structurally_impossible_plan_is_a_planning_error_not_a_crash():
    llm = ScriptedLLM(dag_response([("a", "sql", "q", ["b"]), ("b", "sql", "q", ["a"])]))
    with pytest.raises(PlanningError) as e:
        Planner(llm).plan("anything", [])
    assert e.value.replan is True


def test_transport_failure_is_transient():
    llm = ScriptedLLM(raises=RuntimeError("connection reset"))
    with pytest.raises(TransientError):
        Planner(llm).plan("anything", [])


# ---------------------------------------------------------------- the executor boundary
# What each executor can answer used to be hand-written prose, and it drifted exactly as this
# repo warns hand-written lists do: `chunks` was a grain with a working metric the planner had
# never been told about, and 11 of 22 dimensions went unmentioned. These pin the generated
# version so it cannot go stale again.
def test_every_subject_with_a_metric_reaches_the_planner():
    """The drift that actually happened. A grain the planner has not heard of is a whole
    class of question it has no reason to route to SQL."""
    from triage.core import catalog
    from triage.serve.planner import describe_executors
    text = describe_executors()
    for grain in {m["grain"] for m in catalog.METRICS.values()}:
        assert grain in text, grain


def test_each_subject_is_described_not_just_named():
    """A bare table name tells the planner nothing about what questions it answers."""
    from triage.core import catalog
    from triage.serve.planner import describe_executors
    text = describe_executors()
    for desc in catalog.TABLE_DESC.values():
        assert desc in text


def test_doc_types_come_from_the_corpus_not_a_constant(con):
    from triage.serve.planner import describe_executors
    types = [r[0] for r in con.execute("SELECT DISTINCT doc_type FROM documents")]
    text = describe_executors(types)
    for t in types:
        assert t in text


def test_the_boundary_names_no_measures_or_columns():
    """The prompt tells the planner "do not choose measures, columns or filters" two
    paragraphs later. Listing all 19 metric names above that contradicts it — and stops
    scaling, since subjects grow with TABLES while measure names grow with metrics."""
    from triage.core import catalog
    from triage.serve.planner import describe_executors
    text = describe_executors()
    named = [m for m in catalog.METRICS if m in text]
    assert not named, f"measure names leaked into the planner's boundary: {named}"
    assert "22 attributes" in text          # counted, not enumerated


def test_measure_kinds_are_read_off_the_sql_not_listed():
    """So a new KIND of metric (a median, say) shows up without anyone editing prose."""
    from triage.serve.planner import describe_executors
    text = describe_executors()
    for kind in ("counts", "averages", "rates"):
        assert kind in text


def test_the_boundary_states_what_each_executor_cannot_do():
    """The one part that stays hand-written, because it is a fact about each executor's
    nature rather than its contents — and it is what makes routing decidable."""
    from triage.serve.planner import describe_executors
    text = describe_executors()
    assert "CANNOT read or quote document text" in text
    assert "CANNOT count or aggregate" in text


def test_the_boundary_grows_with_tables_not_with_metrics():
    """The scaling property. At 300 metrics the description must not be 300 lines long."""
    from triage.core import catalog
    from triage.serve.planner import describe_executors
    lines = describe_executors().count("\n")
    assert lines < len(catalog.TABLES) + 20


def test_the_planner_prompt_is_assembled_from_the_yaml_placeholder():
    from triage.core import prompts
    from triage.serve.planner import SYSTEM, describe_executors
    assert "${executors}" in prompts.load()["planner"]["system"]
    assert describe_executors() in SYSTEM


# ---------------------------------------------------------------- subjects: the coarse stage
def test_a_node_may_name_several_subjects():
    """One node can legitimately span tables — "shortages and recalls by firm" is one
    question — so subjects is a list, and narrowing to whichever came first would cost the
    answer."""
    from triage.serve.planner import PlanNode
    n = PlanNode(id="a", kind="sql", question="shortages and recalls by firm",
                 depends_on=[], subjects=["shortages", "recalls"])
    assert n.subjects == ["shortages", "recalls"]


def test_subjects_must_be_real_tables():
    """Closed over the catalogue like every other name the models emit — an invented subject
    is a validation error, not a silently ignored field."""
    import pytest
    from pydantic import ValidationError
    from triage.serve.planner import PlanNode
    with pytest.raises(ValidationError):
        PlanNode(id="a", kind="sql", question="q", depends_on=[], subjects=["invoices"])


def test_subjects_default_to_empty_which_means_do_not_narrow():
    """A planner that is unsure must be able to say so. Empty is the safe answer, because a
    subject left out is a column the executor may never see."""
    from triage.serve.planner import PlanNode
    assert PlanNode(id="a", kind="sql", question="q", depends_on=[]).subjects == []


def test_the_planner_prompt_asks_for_subjects_but_not_columns():
    """The planner has always been shown table subjects; naming them is inside what it already
    knows. Column definitions are not, and letting them in would start it writing plans."""
    from triage.core import prompts
    s = prompts.system("planner")
    assert "SUBJECTS" in s
    assert "Tables, never columns" in s


def test_a_node_carries_only_the_mentions_it_concerns():
    """Decomposition splits a question; the mentions have to split with it. Otherwise both
    halves of a two-entity question receive both entities and each executor has to infer
    which is its own."""
    from triage.serve.planner import PlanNode
    n = PlanNode(id="a", kind="sql", question="how many recalls does Hospira have",
                 depends_on=[], mentions=["Hospira"])
    assert n.mentions == ["Hospira"]


def test_mentions_default_to_empty_for_a_node_that_inherits_from_an_edge():
    """"what do THOSE firms' contracts say" names nobody — the upstream rows carry them."""
    from triage.serve.planner import PlanNode
    assert PlanNode(id="a", kind="docs", question="their contracts", depends_on=["x"]).mentions == []


def test_the_planner_prompt_asks_for_mentions_without_resolving_them():
    """Resolution stays in one place. The planner copies surfaces across; the linker maps
    them to ids, and a planner that started correcting names would be a second linker."""
    from triage.core import prompts
    s = prompts.system("planner")
    assert "MENTIONS" in s
    assert "never resolved" in s
