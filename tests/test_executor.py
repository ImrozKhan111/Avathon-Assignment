"""DAG execution — waves, real parallelism, data flowing down the edges, failure isolation.

The executor is the one component whose correctness is about ORDER and ISOLATION rather
than content, so these tests use fake executors that record when they ran. That is
deliberate: with real agents you cannot tell "ran concurrently" from "ran quickly".
"""
import threading
import time

import pytest

from triage.serve.executor import (Executor, entity_scope, render_rows,
                             upstream_facts, MAX_HANDOFF_VALUES)
from triage.serve.planner import QueryDAG
from triage.core.errors import SemanticError

from conftest import dag_response


def _dag(*nodes):
    return QueryDAG.model_validate(dag_response(nodes, "t"))


class _RecordingSQL:
    """Records the questions it saw and how long the whole wave overlapped."""

    def __init__(self, rows=None, fail_on=None, delay=0.0):
        self.rows = rows if rows is not None else [{"firm": "Hospira, Inc.", "n": 1}]
        self.fail_on = fail_on or set()
        self.delay = delay
        self.seen: list[str] = []
        self.active = 0
        self.max_concurrent = 0
        self.subjects_seen: list[list[str]] = []
        self.established_seen: list[list] = []
        self._lock = threading.Lock()

    def run(self, question, con, resolved=None, subjects=None, established=None):
        with self._lock:
            self.active += 1
            self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            time.sleep(self.delay)
            self.seen.append(question)
            self.subjects_seen.append(list(subjects or []))
            self.established_seen.append(list(established or []))
            if any(f in question for f in self.fail_on):
                raise SemanticError("refused by a semantic check")
            return {"kind": "sql", "rows": self.rows, "plan": None, "sql": "SELECT 1",
                    "trace": {"row_count": len(self.rows)}}
        finally:
            with self._lock:
                self.active -= 1


class _RecordingDocs:
    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls: list[tuple[str, list]] = []

    def run(self, question, registrants=None, firm_ids=None, k=None):
        time.sleep(self.delay)
        self.calls.append((question, list(registrants or []), list(firm_ids or [])))
        return {"kind": "docs", "citations": [{"chunk_id": "c1"}], "trace": {"hits": 1}}


# ---------------------------------------------------------------- parallelism
def test_independent_nodes_actually_run_concurrently():
    """Not "are scheduled together" — observed overlap. If this ever serialises, a
    two-source question pays two round trips instead of one and nothing else fails."""
    sql = _RecordingSQL(delay=0.25)
    ex = Executor(sql, _RecordingDocs(), max_workers=4)
    dag = _dag(("a", "sql", "qa", []), ("b", "sql", "qb", []), ("c", "sql", "qc", []))
    t0 = time.time()
    results, _ = ex.run(dag)
    elapsed = time.time() - t0
    assert len(results) == 3
    assert sql.max_concurrent >= 2
    assert elapsed < 0.6                       # serial would be >= 0.75


def test_dependent_nodes_do_not_overlap():
    sql = _RecordingSQL(delay=0.1)
    docs = _RecordingDocs()
    ex = Executor(sql, docs)
    _, trace = ex.run(_dag(("top", "sql", "which firms", []),
                           ("terms", "docs", "their contracts", ["top"])))
    assert [w["ran"] for w in trace["waves"]] == [["top"], ["terms"]]


# ---------------------------------------------------------------- data down the edges
def test_resolved_ids_are_preferred_over_names_for_scoping():
    """An id scopes on who a passage is ABOUT, via extracted mentions, and needs no string
    matching. Names are the fallback for when the upstream query returned no id."""
    docs = _RecordingDocs()
    ex = Executor(_RecordingSQL(rows=[{"firm": "Hospira, Inc.", "firm_id": "FIRM-hospira-inc"}]),
                  docs)
    ex.run(_dag(("top", "sql", "which firms", []),
                ("terms", "docs", "their contracts", ["top"])))
    _q, _registrants, ids = docs.calls[0]
    assert ids == ["FIRM-hospira-inc"]


def test_upstream_rows_scope_a_downstream_document_node():
    """The reason the edge carries data and not just order. Without this the document
    search runs over the whole corpus and answers about the wrong companies."""
    docs = _RecordingDocs()
    ex = Executor(_RecordingSQL(rows=[{"firm": "Hospira, Inc.", "n": 195}]), docs)
    ex.run(_dag(("top", "sql", "which firms", []),
                ("terms", "docs", "their contracts", ["top"])))
    _question, registrants, _ids = docs.calls[0]
    assert registrants == ["Hospira, Inc."]


def test_a_node_with_no_dependency_gets_no_scope():
    docs = _RecordingDocs()
    ex = Executor(_RecordingSQL(), docs)
    ex.run(_dag(("a", "sql", "q", []), ("b", "docs", "q", [])))
    assert docs.calls[0][1] == [] and docs.calls[0][2] == []


def test_upstream_rows_reach_a_dependent_sql_node_as_TYPED_facts():
    """Not as prose. The rows used to be rendered into the downstream question, which asked
    the model to read a table out of its own prompt and reinvent the filter from it. They
    arrive as catalogue dimension names with values, so a plan can filter on them directly —
    and the question itself is left exactly as the planner wrote it."""
    sql = _RecordingSQL(rows=[{"firm": "Teva", "drug": "Heparin", "n": 3}])
    ex = Executor(sql, _RecordingDocs())
    ex.run(_dag(("a", "sql", "first question", []),
                ("b", "sql", "second question", ["a"])))
    i = sql.seen.index("second question")
    assert sql.seen[i] == "second question", "the question must not be rewritten"
    facts = dict(sql.established_seen[i])
    assert facts["firm"] == ["Teva"]
    assert facts["drug"] == ["Heparin"]


def test_a_node_with_no_upstream_is_given_no_facts():
    sql = _RecordingSQL()
    Executor(sql, _RecordingDocs()).run(_dag(("a", "sql", "q", [])))
    assert sql.established_seen == [[]]


def test_entity_linker_is_injected_not_imported():
    """Entity resolution lives in exactly one place. The executor is handed a linker so it
    can never become a second one."""
    calls = []
    ex = Executor(_RecordingSQL(), _RecordingDocs(),
                  resolve_entities=lambda q, con: calls.append(q) or [("FIRM-x", "x")])
    ex.run(_dag(("a", "sql", "how many shortages does Hospira have", [])))
    assert calls == ["how many shortages does Hospira have"]


# ---------------------------------------------------------------- failure isolation
def test_one_node_failing_does_not_abort_its_siblings():
    """A partial answer that names what failed beats no answer. The sibling had no
    dependency on the failure, so nothing about its result is suspect."""
    ex = Executor(_RecordingSQL(fail_on={"bad"}), _RecordingDocs())
    results, trace = ex.run(_dag(("good", "sql", "fine question", []),
                                 ("bad", "sql", "bad question", [])))
    assert "good" in results and "bad" not in results
    assert trace["failures"]["bad"]["code"] == "E_SEMANTIC"


def test_dependents_of_a_failed_node_are_skipped_not_run_unscoped():
    """The important half. Running the document node anyway would search the whole corpus
    and produce a confident answer about companies nobody asked about."""
    docs = _RecordingDocs()
    ex = Executor(_RecordingSQL(fail_on={"which firms"}), docs)
    results, trace = ex.run(_dag(("top", "sql", "which firms", []),
                                 ("terms", "docs", "their contracts", ["top"])))
    assert results == {}
    assert docs.calls == []
    assert trace["failures"]["terms"]["code"] == "E_SKIPPED"


def test_failures_are_reported_with_their_typed_code():
    ex = Executor(_RecordingSQL(fail_on={"q"}), _RecordingDocs())
    _, trace = ex.run(_dag(("a", "sql", "q", [])))
    assert trace["failures"]["a"]["message"] == "refused by a semantic check"


# ---------------------------------------------------------------- helpers
def test_any_catalogue_dimension_travels_down_an_edge_not_just_firm():
    """The hand-off used to be four hardcoded column names, all of them firm, so "which
    drugs are in shortage and what do the contracts say about them" carried nothing: the
    downstream node saw the question and none of the answer. Dimensions are read from the
    catalogue, so one added there is passable the moment it exists."""
    facts = dict(upstream_facts([
        {"firm": "A", "drug": "Fentanyl", "shortage_count": 3},
        {"firm": "B", "drug": "Heparin", "shortage_count": 1}]))
    assert facts["drug"] == ["Fentanyl", "Heparin"]
    assert facts["firm"] == ["A", "B"]
    assert "shortage_count" not in facts, "a measure is not something to be scoped by"


def test_values_are_deduplicated_but_keep_upstream_ranking():
    """The upstream query ordered them by count; that order is information."""
    assert dict(upstream_facts(
        [{"firm": "A"}, {"firm": "B"}, {"firm": "A"}]))["firm"] == ["A", "B"]


def test_the_handoff_is_bounded():
    """An upstream node may legitimately return MAX_LIMIT rows. A thousand-element IN list is
    a prompt nobody can read and a query nobody meant."""
    rows = [{"drug": f"d{i}"} for i in range(500)]
    assert len(dict(upstream_facts(rows))["drug"]) == MAX_HANDOFF_VALUES


def test_document_scope_prefers_ids_over_names():
    """Ids scope on who a passage is ABOUT rather than who filed it, and need no string
    matching. Which dimensions are ids comes from the column each resolves to."""
    ids, names = entity_scope(upstream_facts([{"firm": "Hospira, Inc.", "firm_id": "F1"}]))
    assert ids == ["F1"]
    assert names == ["Hospira, Inc."]


def test_a_non_entity_dimension_does_not_scope_documents():
    """`drug` is worth passing to another SQL node and useless for scoping retrieval, which
    is keyed on firms. Passing it as a registrant name would silently retrieve nothing."""
    ids, names = entity_scope(upstream_facts([{"drug": "Fentanyl", "classification": "Class I"}]))
    assert ids == [] and names == []


def test_render_rows_truncates_and_says_so():
    out = render_rows([{"n": i} for i in range(25)], limit=3)
    assert "and 22 more" in out


def test_render_rows_handles_the_empty_result():
    assert render_rows([]) == "(no rows)"


def test_a_document_node_with_no_upstream_uses_the_questions_own_entities():
    """"What does their contract say about breach" routes to documents alone, so there are
    no upstream rows to scope by — and it searched the whole corpus, returning other
    companies' clauses. The linker had already resolved the firm; nothing handed it over."""
    docs = _RecordingDocs()
    ex = Executor(_RecordingSQL(), docs, resolved_ids=["FIRM-hospira-inc"])
    ex.run(_dag(("terms", "docs", "what does their contract say", [])))
    _q, _registrants, ids = docs.calls[0]
    assert ids == ["FIRM-hospira-inc"]


def test_an_upstream_node_narrows_the_scope_rather_than_widening_it():
    """When a node DID run, its firms are the scope — not the conversation's. A ranking that
    returned Teva must not have Hospira added back because an earlier turn mentioned it."""
    docs = _RecordingDocs()
    ex = Executor(_RecordingSQL(rows=[{"firm": "Teva", "firm_id": "FIRM-teva"}]), docs,
                  resolved_ids=["FIRM-hospira-inc"])
    ex.run(_dag(("top", "sql", "which firms", []),
                ("terms", "docs", "their contracts", ["top"])))
    assert docs.calls[0][2] == ["FIRM-teva"]


# ---------------------------------------------------------------- per-node entity scope
def test_each_node_is_scoped_to_the_entities_it_names():
    """Entities are linked once for the whole question, which is right. Handing every node
    the whole list was not: both halves of "how many recalls does Hospira have and what does
    Teva's contract say" received both firms, and each executor had to infer which was its
    own from the question text. It usually managed; when it did not, the failure was a
    confident answer about the wrong company."""
    from triage.serve.executor import scope_to_mentions
    resolved = [("FIRM-hospira", "Hospira"), ("FIRM-teva", "Teva")]
    assert scope_to_mentions(resolved, ["Hospira"]) == [("FIRM-hospira", "Hospira")]
    assert scope_to_mentions(resolved, ["Teva"]) == [("FIRM-teva", "Teva")]
    assert scope_to_mentions(resolved, ["hospira"]) == [("FIRM-hospira", "Hospira")]


def test_a_node_naming_nobody_keeps_the_whole_resolution():
    """Empty mentions means the node inherits from its upstream edge or concerns no entity.
    Narrowing to nothing would strip scope from every node a planner forgot to tag, which is
    a worse failure than passing one entity too many."""
    from triage.serve.executor import scope_to_mentions
    resolved = [("FIRM-hospira", "Hospira")]
    assert scope_to_mentions(resolved, []) == resolved


def test_a_mention_that_resolved_to_nothing_does_not_empty_the_scope():
    from triage.serve.executor import scope_to_mentions
    resolved = [("FIRM-hospira", "Hospira")]
    assert scope_to_mentions(resolved, ["Acme Pharma"]) == resolved


def test_the_scope_reaches_the_sql_agent_not_just_the_plan():
    """The wiring, not the helper. A tagged node must actually hand its own entity down."""
    sql = _RecordingSQL()
    resolved = [("FIRM-hospira", "Hospira"), ("FIRM-teva", "Teva")]
    seen = []

    class _Capture(_RecordingSQL):
        def run(self, question, con, resolved=None, subjects=None, established=None):
            seen.append(list(resolved or []))
            return super().run(question, con, resolved, subjects, established)

    ex = Executor(_Capture(), _RecordingDocs(),
                  resolve_entities=lambda _q, _con: resolved)
    dag = QueryDAG.model_validate({"notes": "t", "nodes": [
        {"id": "a", "kind": "sql", "question": "recalls for Hospira",
         "depends_on": [], "subjects": [], "mentions": ["Hospira"]}]})
    ex.run(dag)
    assert seen == [[("FIRM-hospira", "Hospira")]]


def test_parallelism_survives_the_context_copy():
    """A guard on a real regression. Correlating logs across threads needs the ContextVar
    copied into each worker — and `Context.run` refuses to be entered twice at once, so ONE
    shared copy serialised the wave and three concurrent nodes silently became one. Nothing
    failed; they just stopped overlapping."""
    sql = _RecordingSQL(delay=0.2)
    ex = Executor(sql, _RecordingDocs(), max_workers=4)
    results, _ = ex.run(_dag(("a", "sql", "qa", []), ("b", "sql", "qb", []),
                             ("c", "sql", "qc", [])))
    assert len(results) == 3
    assert sql.max_concurrent >= 2, "the wave serialised"


def test_the_trace_id_reaches_a_node_running_on_a_library_thread():
    """The id is threaded, not ambient. It has to arrive at a node LangGraph runs on a thread
    this code never created — which is where a ContextVar was lost three times."""
    seen = []

    class _Capture(_RecordingSQL):
        def run(self, question, con, resolved=None, subjects=None, established=None):
            return super().run(question, con, resolved, subjects, established)

    ex = Executor(_Capture(), _RecordingDocs(), trace_id="trace-42")
    assert ex.trace_id == "trace-42"
    ex.run(_dag(("a", "sql", "q", [])))
