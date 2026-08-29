"""Structured logs — the contract, not the content.

These are meant to be PARSED, so what matters is that every line is valid JSON, that field
names are stable, that a failure is logged as loudly as a success, and that the correlation
id survives the thread boundary. The last one is not incidental: the executor runs nodes
concurrently, so those lines interleave, and an id that does not cross into a pool thread
defeats the only reason the id exists.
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
    obs.new_question("q")
    obs.log("a.b", n=1)
    obs.log("c.d", n=2, s="x")
    assert [r["event"] for r in lines(captured)] == ["a.b", "c.d"]


def test_every_line_carries_the_correlation_id(captured):
    qid = obs.new_question("q")
    obs.log("one")
    obs.log("two")
    assert {r["qid"] for r in lines(captured)} == {qid}


def test_the_id_survives_a_thread_boundary():
    """A ContextVar does not cross into a pool thread on its own. Every node logged
    `qid: "-"` until the executor copied the context explicitly — and node lines are exactly
    the ones that interleave, so an uncorrelated one is unreadable."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    qid = obs.new_question("q")
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert pool.submit(ctx.run, obs.qid).result() == qid
        assert pool.submit(obs.qid).result() != qid, "plain submit must NOT carry it"


def test_a_failure_is_timed_and_named_not_swallowed(captured):
    """A call that took 30 seconds and then failed is a different problem from one that
    failed instantly, so the timer records latency on the error path too — and re-raises."""
    obs.new_question("q")
    with pytest.raises(ValueError):
        with obs.timer("thing", node="x"):
            raise ValueError("boom")
    rec = lines(captured)[0]
    assert rec["ok"] is False and rec["error"] == "ValueError"
    assert "ms" in rec and rec["node"] == "x"


def test_the_timer_records_success_too(captured):
    obs.new_question("q")
    with obs.timer("thing"):
        pass
    assert lines(captured)[0]["ok"] is True


def test_logging_can_be_turned_off(monkeypatch):
    """`TRIAGE_LOG=off`. The suite sets it, so a test run does not emit thousands of lines."""
    monkeypatch.setattr(obs, "_DEST", "off")
    assert obs._stream() is None
    obs.log("should.not.raise", x=1)          # a disabled logger must still be callable


def test_the_question_itself_is_never_logged(captured):
    """A log carrying the payload inherits the retention problem of the data it describes.
    `question.start` records the LENGTH, never the text."""
    obs.new_question("what does Hospira's contract say")
    obs.log("question.start", chars=34)
    assert "Hospira" not in captured.getvalue()
