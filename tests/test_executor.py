"""DAG execution — waves, real parallelism, data flowing down the edges, failure isolation.

The executor is the one component whose correctness is about ORDER and ISOLATION rather
than content, so these tests use fake executors that record when they ran. That is
deliberate: with real agents you cannot tell "ran concurrently" from "ran quickly".
"""
import threading
import time

import pytest

from triage.executor import Executor, firm_names_from, render_rows
from triage.planner import QueryDAG
from triage.errors import SemanticError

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
        self._lock = threading.Lock()

    def run(self, question, con, resolved=None, subjects=None):
        with self._lock:
            self.active += 1
            self.max_concurrent = max(self.max_concurrent, self.active)
        try:
            time.sleep(self.delay)
            self.seen.append(question)
            self.subjects_seen.append(list(subjects or []))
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


def test_upstream_rows_are_given_to_a_dependent_sql_node_as_context():
    sql = _RecordingSQL(rows=[{"firm": "Teva", "n": 3}])
    ex = Executor(sql, _RecordingDocs())
    ex.run(_dag(("a", "sql", "first question", []),
                ("b", "sql", "second question", ["a"])))
    downstream = [q for q in sql.seen if q.startswith("second question")][0]
    assert "Already established" in downstream and "Teva" in downstream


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
def test_firm_names_are_read_from_catalogue_dimension_columns():
    assert firm_names_from([{"firm": "A"}, {"firm": "B"}]) == ["A", "B"]
    assert firm_names_from([{"recall_firm": "C"}]) == ["C"]
    assert firm_names_from([{"shortage_count": 3}]) == []
    assert firm_names_from([]) == []


def test_firm_names_are_deduplicated_but_keep_upstream_ranking():
    """The upstream query ordered them by count; that order is information."""
    assert firm_names_from([{"firm": "A"}, {"firm": "B"}, {"firm": "A"}]) == ["A", "B"]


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
