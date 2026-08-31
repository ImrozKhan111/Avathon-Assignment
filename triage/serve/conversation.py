"""The question pipeline as a graph, so a clarification PAUSES instead of unwinding.

WHAT THIS FIXES. Asking "which Abbott did you mean?" used to abandon the run. The reply came
back as a fresh question and everything before the clarification — gate, linker, planner —
ran again to apply one word. `interrupt()` suspends the graph where it stands, the state is
checkpointed, and `Command(resume=...)` continues from that exact point, across a process
restart if need be.

WHY THE GATE STILL SEES THE REPLY FIRST. `Command(resume=value)` hands the value straight to
the node that paused, which would mean the linker receiving "never mind, show me shortages
instead" as though it were a choice of firm. So the resumed node does not trust the reply: it
asks the gate what the reply IS, and only applies it as an answer when the gate says it
answers the question AND the reply actually names the option it claims. A reply that abandons
the clarification ends the run, and the caller starts a fresh turn with it.

That check is not decoration. Offered "1. Abbott Laboratories" and "2. Abbott's Compounding
Pharmacy", a user replying "Abbott Molecular" — a firm in NEITHER — was read as option 1, and
would have been handed Abbott Laboratories' recall count as though they had asked for it.

WHAT IS NOT HERE. Conversation history stays in `session.py`. The checkpointer holds where a
RUN paused; the session holds what was said, which is a different lifetime with a different
consumer — the gate renders it into its prompt, and it outlives any single run.
"""
from __future__ import annotations
import operator
import os
import re
import sqlite3
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .. import ROOT
from ..core import linker, obs

CHECKPOINT_PATH = os.path.join(ROOT, "data", "checkpoints.sqlite")


class QState(TypedDict, total=False):
    """What survives a pause. Deliberately small: text, the resolved ids, and the plan — not
    the rows, which can be large and are re-derivable."""
    question: str            # as the user typed it
    reframed: str            # self-contained, from the gate
    mentions: list
    resolved: list           # [(firm_id, surface)]
    pending: dict            # the clarification we are waiting on
    answered_new_question: bool
    normalized: str          # the question after normalisation, for the session record
    # Appended, not replaced. Without the reducer each node's return overwrites the last, so
    # the gate's entry vanished the moment the linker returned one and the trace showed a
    # pipeline that had never run its first step.
    trace: Annotated[list, operator.add]
    result: dict             # what `run_rest` produced, handed back to the caller


def option_named_outright(reply: str, options: list[dict]) -> int | None:
    """The index of the option this reply simply NAMES, or None if it does not name exactly
    one. Deterministic, and consulted before the gate's judgement.

    Clicking a button in the UI sends the option's name back as the next turn. That is not a
    question needing classification, and routing it through a model meant the button worked
    almost always — which is worse than never, because the failure is invisible until it
    happens in front of someone. Observed live: "Abbott Laboratories" was read as a new
    question, re-entered the linker as a fresh surface, and came back asking again with a
    WIDER list, because "laboratories" then matched on its own.

    The reply must be nothing BUT the name: every word it contains has to appear in that
    option, so "Abbott Laboratories" chooses while "what about Abbott Laboratories' shortages"
    stays a question for the gate. A reply matching several options chooses none — "Abbott" is
    a subset of both Abbotts, which is the ambiguity we asked about.
    """
    words = set(re.findall(r"[a-z0-9]+", (reply or "").lower()))
    if not words:
        return None
    hits = [i for i, o in enumerate(options)
            if words <= set(re.findall(r"[a-z0-9]+", (o.get("name") or "").lower()))]
    return hits[0] if len(hits) == 1 else None


def reply_matches_option(reply: str, options: list[dict], i: int) -> bool:
    """Does the reply actually name the option the gate picked?

    Positional replies are trusted, because there is nothing to check them against: "the
    first one" shares no word with any option and is unambiguous anyway. A reply that names
    something is checked — and only on the words that DISCRIMINATE, since "abbott" appears in
    every option and so proves nothing about which was meant.
    """
    words = set(re.findall(r"[a-z0-9]+", (reply or "").lower()))
    per_option = [set(re.findall(r"[a-z0-9]+", o["name"].lower())) for o in options]
    if not per_option or not (0 <= i < len(per_option)):
        return False
    shared = set.intersection(*per_option)
    if not (words & set().union(*per_option)):
        return True                                   # positional: "the first one", "2"
    return bool(words & (per_option[i] - shared))


def build_graph(gate_check, resolve, run_rest, checkpointer=None):
    """`gate_check(question, history)`, `resolve(mentions)`, `run_rest(state)` are injected —
    the graph decides only what happens when, exactly as the DAG pipeline does."""

    def gate(state: QState) -> dict:
        g = gate_check(state["question"], state.get("history", []))
        # Primitives only. Everything on this state is written to the checkpoint on every
        # step, so it has to be small and serialisable — an object graph here would be
        # pickled into SQLite and would break the moment its class changed.
        return {"reframed": g.question, "mentions": list(g.mentions),
                "normalized": g.normalized,
                "trace": [{"node": "gate", **g.as_trace()}]}

    def link(state: QState) -> dict:
        resolution = resolve(state["mentions"])
        unresolved = resolution.needs_user()
        if not unresolved:
            return {"resolved": resolution.resolved(),
                    "trace": [{"node": "linker", **resolution.as_trace()}]}

        question, options = linker.clarification_for(unresolved[0])
        # Everything above re-runs on resume, which is why nothing expensive happens after
        # this line: the graph suspends HERE and continues from HERE.
        reply = interrupt({"agent": "entity_linker", "question": question,
                           "options": options, "surface": unresolved[0].surface,
                           "status": unresolved[0].status})

        # A reply that simply names one option is applied without a model call — a choice we
        # rendered as a button should not depend on a classifier. Anything else is the gate's
        # to judge, and the reply is NOT trusted until it says so.
        i = option_named_outright(reply, options)
        if i is not None:
            chosen = options[i]
            picked = linker.Resolution.chosen(unresolved[0].surface,
                                              chosen["firm_id"], chosen["name"])
            return {"resolved": picked.resolved(), "answered_new_question": False,
                    "trace": [{"node": "linker", "resumed": True, "named_outright": True,
                               **picked.as_trace()}]}

        g = gate_check(reply, state.get("history", []))
        if not g.answers_clarification or not reply_matches_option(
                reply, options, g.chosen_option - 1):
            # They asked something else, so this run ENDS rather than looping back to the
            # gate. Re-entering the graph inside a resume makes the next `interrupt()`
            # consume the SAME reply again and the run spins to the recursion limit — which
            # is exactly what it did. A reply that abandons a clarification is a new turn,
            # and the caller starts one.
            return {"question": reply, "answered_new_question": True,
                    "trace": [{"node": "linker", "abandoned_clarification": True}]}

        chosen = options[g.chosen_option - 1]
        picked = linker.Resolution.chosen(unresolved[0].surface,
                                          chosen["firm_id"], chosen["name"])
        return {"resolved": picked.resolved(), "answered_new_question": False,
                "trace": [{"node": "linker", "resumed": True, **picked.as_trace()}]}

    def after_link(state: QState) -> str:
        return END if state.get("answered_new_question") else "rest"

    def rest(state: QState) -> dict:
        return {"result": run_rest(state)}

    g = StateGraph(QState)
    g.add_node("gate", gate)
    g.add_node("link", link)
    g.add_node("rest", rest)
    g.add_edge(START, "gate")
    g.add_edge("gate", "link")
    g.add_conditional_edges("link", after_link, {END: END, "rest": "rest"})
    g.add_edge("rest", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def sqlite_checkpointer(path: str = CHECKPOINT_PATH):
    """Durable across process restarts, which is the whole point — a clarification asked by
    one process must be answerable by the next. `check_same_thread=False` because the graph
    runs nodes on its own threads."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    os.makedirs(os.path.dirname(path), exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    saver.setup()
    return saver


class Conversation:
    """One graph, many threads. `thread_id` is the session id, so resuming is just invoking
    the same thread with a `Command`."""

    def __init__(self, gate_check, resolve, run_rest, checkpointer=None):
        self.app = build_graph(gate_check, resolve, run_rest, checkpointer)

    def ask(self, question: str, thread_id: str, history: list | None = None) -> dict:
        return self._invoke({"question": question, "history": history or [],
                             "trace": [], "mentions": [], "resolved": []}, thread_id)

    def reply(self, text: str, thread_id: str) -> dict:
        from langgraph.types import Command
        return self._invoke(Command(resume=text), thread_id)

    def is_paused(self, thread_id: str) -> bool:
        """Whether a run on this thread stopped mid-graph and is waiting on a reply.

        Read from the checkpointer rather than tracked separately: `next` is non-empty only
        while a node is still owed execution, which is exactly what `interrupt()` leaves
        behind. A second source of truth here would be one that could disagree.
        """
        try:
            st = self.app.get_state({"configurable": {"thread_id": thread_id}})
        except Exception:
            return False
        return bool(getattr(st, "next", ()))

    def _invoke(self, payload: Any, thread_id: str) -> dict:
        out = self.app.invoke(payload, {"configurable": {"thread_id": thread_id},
                                        "recursion_limit": 40})
        if out.get("answered_new_question"):
            # Not an answer to what we asked. The caller asks it as a fresh question, on a
            # fresh thread — this one is finished and its pending state is moot.
            return {"paused": False, "abandoned": True, "question": out["question"],
                    "trace": out.get("trace", [])}
        pending = out.get("__interrupt__")
        if pending:
            value = pending[0].value
            obs.log("clarification.asked", agent=value.get("agent"),
                    options=len(value.get("options") or []))
            return {"paused": True, "pending": value, "trace": out.get("trace", [])}
        return {"paused": False, **out}
