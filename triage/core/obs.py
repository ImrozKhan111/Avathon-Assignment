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
import contextvars
import json
import os
import sys
import threading
import time
import uuid

# The question this thread is working on. A ContextVar rather than a parameter threaded
# through every call: the alternative is an argument on every agent method that exists only
# for logging, which is how observability ends up shaping the interfaces it observes.
_QID: contextvars.ContextVar[str] = contextvars.ContextVar("qid", default="-")

_LOCK = threading.Lock()
_DEST = os.environ.get("TRIAGE_LOG", "").strip()


def _stream():
    if _DEST.lower() in ("off", "0", "none"):
        return None
    if _DEST:
        return open(_DEST, "a")
    return sys.stderr


def new_question(question: str) -> str:
    """Start a correlation id for one question. Returns it so the caller can report it."""
    qid = uuid.uuid4().hex[:12]
    _QID.set(qid)
    return qid


def qid() -> str:
    return _QID.get()


def adopt_question(qid_: str) -> None:
    """Take on an id decided elsewhere. Needed because LangGraph runs workers on its own
    threads and a ContextVar does not cross a thread boundary, so the id travels in the
    payload and is re-set on arrival. Correlating those lines is the whole reason the id
    exists — they are the ones that interleave."""
    _QID.set(qid_)


def log(event: str, **fields) -> None:
    """One event. Field names are stable — these lines are meant to be parsed, not read."""
    out = _stream()
    if out is None:
        return
    rec = {"ts": round(time.time(), 3), "qid": _QID.get(), "event": event}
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

    def __init__(self, event: str, **fields):
        self.event, self.fields = event, fields

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        log(self.event,
            ms=round((time.perf_counter() - self.t0) * 1000, 1),
            ok=exc_type is None,
            **({"error": exc_type.__name__} if exc_type else {}),
            **self.fields)
        return False
