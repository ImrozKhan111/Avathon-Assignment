"""Structured logs — one JSON object per line, to stderr.

WHAT THIS IS NOT. It is not monitoring. Nothing aggregates these, nothing alerts on them, and
there is no dashboard; a real deployment would ship them to something that does. What they
give you today is the ability to answer "what did the system do, and what did it cost" for a
question that has already happened, without re-running it.

WHY NOT THE TRACE. `cli.answer` already returns a full forensic trace — every prompt, every
plan, every row. That is the right thing to READ when one answer went wrong, and the wrong
thing to keep: it is 32 KB for a two-node question, contains the user's question verbatim,
and only exists in the process that produced it. Logs are the other half — small, flat, one
line per event, and emitted as they happen so a run that crashes still leaves a record.

WHY STDERR. `cli.py` writes answers to stdout. Logs on the same stream would corrupt piped
output, and the one thing worse than no logs is logs that break the program.

    TRIAGE_LOG=off      silence them (tests set this; see tests/conftest.py)
    TRIAGE_LOG=path     append to a file instead of stderr

Every line carries `qid`, a per-question correlation id, so the agent calls belonging to one
question can be picked out of interleaved output — the executor runs nodes on threads, so
they WILL interleave.
"""
from __future__ import annotations
import json
import os
import sys
import threading
import time
import uuid

_LOCK = threading.Lock()
_DEST = os.environ.get("TRIAGE_LOG", "").strip()


def _stream():
    if _DEST.lower() in ("off", "0", "none"):
        return None
    if _DEST:
        return open(_DEST, "a")
    return sys.stderr


def new_question() -> str:
    """A correlation id for one question. The caller HOLDS it and passes it to whatever logs.

    It used to live in a ContextVar, which read well and broke three times: a ContextVar does
    not cross a thread boundary, so it was lost by the old thread pool, then by LangGraph's
    workers, then again by a fix that shared one copied context across threads. Ambient state
    is exactly the wrong shape for something that must survive every concurrency boundary in
    the system, including the ones a library owns and I do not. Passed explicitly, there is
    no boundary to survive.
    """
    return uuid.uuid4().hex[:12]


def log(event: str, qid: str = "-", **fields) -> None:
    """One event. Field names are stable — these lines are meant to be parsed, not read.

    `qid` is a plain argument. A line without one is still emitted, as "-", because a log
    that refuses to record something is worse than one that records it uncorrelated — but a
    "-" in production means a call site forgot, and `tests/test_obs.py` asserts that a whole
    question emits exactly one id.
    """
    out = _stream()
    if out is None:
        return
    rec = {"ts": round(time.time(), 3), "qid": qid, "event": event}
    for k, v in fields.items():
        # Never log the question or any document text. A log that carries the payload has the
        # retention problem of the data it describes, and these are meant to be cheap to keep.
        rec[k] = v
    line = json.dumps(rec, default=str, separators=(",", ":"))
    with _LOCK:                       # executor nodes run on threads; interleaved half-lines
        out.write(line + "\n")        # would make the whole file unparseable
        out.flush()


class timer:
    """Times a block and logs it, whether it succeeded or not.

    A failure with no latency recorded is the one you most want the number for — a call that
    took 30 seconds and then timed out is a different problem from one that failed instantly.
    """

    def __init__(self, event: str, qid: str = "-", **fields):
        self.event, self.qid, self.fields = event, qid, fields

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        log(self.event, qid=self.qid,
            ms=round((time.perf_counter() - self.t0) * 1000, 1),
            ok=exc_type is None,
            **({"error": exc_type.__name__} if exc_type else {}),
            **self.fields)
        return False
