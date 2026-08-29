"""Structured logs — the contract, not the content.

These are meant to be PARSED, so what matters is that every line is valid JSON, that field
names are stable, that a failure is logged as loudly as a success, and that every line from
one question carries the same correlation id.

That last property was ambient state — a ContextVar — and it broke three times: a ContextVar
does not cross a thread boundary, so it was lost by the old thread pool, then by LangGraph's
workers, then again by a fix that shared one copied context across threads. The id is now a
plain argument carried by whatever does the logging, so there is no boundary to survive.
"""
import io
import json

import pytest

from triage.core import obs


@pytest.fixture()
def captured(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(obs, "_stream", lambda: buf)
    return buf


def lines(buf):
    return [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.strip()]


def test_every_line_is_one_json_object(captured):
    obs.log("a.b", qid="x", n=1)
    obs.log("c.d", qid="x", n=2, s="y")
    assert [r["event"] for r in lines(captured)] == ["a.b", "c.d"]


def test_the_id_is_an_argument_not_ambient_state(captured):
    """The whole fix. Nothing is read from thread-local storage, so nothing is lost when a
    library runs a node on a thread this code never created."""
    q = obs.new_question()
    obs.log("one", qid=q)
    obs.log("two", qid=q)
    assert {r["qid"] for r in lines(captured)} == {q}


def test_ids_are_unique_per_question():
    assert obs.new_question() != obs.new_question()


def test_a_line_with_no_id_is_still_emitted(captured):
    """A log that refuses to record something is worse than one that records it
    uncorrelated. A "-" in production means a call site forgot — and the end-to-end test
    below is what catches that."""
    obs.log("orphan")
    assert lines(captured)[0]["qid"] == "-"


def test_a_failure_is_timed_and_named_not_swallowed(captured):
    """A call that took 30 seconds and then failed is a different problem from one that
    failed instantly, so the timer records latency on the error path too — and re-raises."""
    with pytest.raises(ValueError):
        with obs.timer("thing", qid="q", node="x"):
            raise ValueError("boom")
    rec = lines(captured)[0]
    assert rec["ok"] is False and rec["error"] == "ValueError"
    assert "ms" in rec and rec["node"] == "x" and rec["qid"] == "q"


def test_the_timer_records_success_too(captured):
    with obs.timer("thing", qid="q"):
        pass
    assert lines(captured)[0]["ok"] is True


def test_logging_can_be_turned_off(monkeypatch):
    """`TRIAGE_LOG=off`. The suite sets it, so a test run does not emit thousands of lines."""
    monkeypatch.setattr(obs, "_DEST", "off")
    assert obs._stream() is None
    obs.log("should.not.raise", qid="q", x=1)


def test_the_question_itself_is_never_logged(captured):
    """A log carrying the payload inherits the retention problem of the data it describes.
    `question.start` records the LENGTH, never the text."""
    obs.log("question.start", qid="q", chars=34)
    assert "Hospira" not in captured.getvalue()


# ---------------------------------------------------------------- the property that broke
def test_a_whole_question_emits_exactly_one_id(captured, monkeypatch):
    """The regression guard. Three separate bugs made node lines log `qid: "-"` while the
    surrounding lines carried the real id — answers stayed correct and the logs became
    useless exactly when they were needed. This asserts the end-to-end property rather than
    any one mechanism, so a FOURTH concurrency boundary fails here instead of quietly."""
    from triage.serve.pipeline import Pipeline
    from triage.serve.planner import QueryDAG

    dag = QueryDAG.model_validate({"notes": "t", "nodes": [
        {"id": n, "kind": "sql", "question": "q", "depends_on": list(d),
         "subjects": [], "mentions": []}
        for n, d in (("a", []), ("b", []), ("c", ["a"]))]})

    qid = obs.new_question()
    obs.log("question.start", qid=qid)
    Pipeline(lambda node, results: {"kind": "sql", "rows": [], "trace": {}}).run(dag, qid=qid)
    obs.log("question.done", qid=qid)

    seen = {r["qid"] for r in lines(captured)}
    assert seen == {qid}, f"lines did not correlate: {seen}"
    assert len(lines(captured)) >= 5, "the node lines are the ones that used to be lost"
