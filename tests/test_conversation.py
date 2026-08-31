"""The clarification pause, on LangGraph.

What this replaced: asking "which Abbott did you mean?" used to ABANDON the run, and the
reply came back as a fresh question — gate, linker and planner all re-ran to apply one word.
`interrupt()` suspends the graph where it stands and `Command(resume=...)` continues from
there, across a process restart.

The behaviour that had to survive the migration is the one that makes it safe: the reply is
never trusted as an answer just because we asked a question.
"""
import os
import tempfile
from dataclasses import dataclass, field

import pytest

from triage.core import linker
from triage.serve.conversation import Conversation, reply_matches_option, sqlite_checkpointer

OPTIONS = [{"firm_id": "F1", "name": "Abbott Laboratories"},
           {"firm_id": "F2", "name": "Abbott's Compounding Pharmacy, Inc."}]


@dataclass
class FakeGate:
    question: str
    mentions: list = field(default_factory=list)
    answers_clarification: bool = False
    chosen_option: int = 0
    normalized: str = ""            # the graph records it; the real GateResult carries it

    def as_trace(self):
        return {"question": self.question}


def conversation(gate_for: dict, checkpointer=None):
    """`gate_for` maps a reply to what the gate says about it; anything else is a question
    mentioning Abbott, which the resolver finds ambiguous."""
    def gate_check(q, history):
        return gate_for.get(q, FakeGate(question=q, mentions=["Abbott"]))

    def resolve(mentions):
        if not mentions:
            return linker.Resolution()
        return linker.Resolution(mentions=[linker.Mention(surface="Abbott", candidates=[
            linker.Candidate(firm_id=o["firm_id"], name=o["name"],
                             match_tokens=o["name"], score=1.0) for o in OPTIONS])])

    return Conversation(gate_check, resolve,
                        lambda st: {"trace": [{"node": "rest"}]}, checkpointer)


# ---------------------------------------------------------------- pause and resume
def test_an_ambiguous_mention_pauses_rather_than_guessing():
    c = conversation({})
    out = c.ask("how many recalls does Abbott have", "t")
    assert out["paused"] is True
    assert [o["name"] for o in out["pending"]["options"]] == [o["name"] for o in OPTIONS]


def test_answering_resumes_from_the_pause_and_applies_the_choice():
    c = conversation({"the first one": FakeGate(question="q", answers_clarification=True,
                                                chosen_option=1)})
    c.ask("how many recalls does Abbott have", "t")
    assert c.reply("the first one", "t")["resolved"] == [("F1", "Abbott")]


def test_the_pause_survives_a_process_restart():
    """The reason the checkpointer earns its dependency. A clarification asked by one process
    must be answerable by the next — the hand-rolled version could not do this, because the
    partial run existed only in the memory of the process that started it."""
    db = os.path.join(tempfile.mkdtemp(), "cp.sqlite")
    gate = {"the second": FakeGate(question="q", answers_clarification=True, chosen_option=2)}
    conversation(gate, sqlite_checkpointer(db)).ask("recalls for Abbott", "s1")
    resumed = conversation(gate, sqlite_checkpointer(db)).reply("the second", "s1")
    assert resumed["resolved"] == [("F2", "Abbott")]


# ---------------------------------------------------------------- the reply is not trusted
def test_a_reply_naming_a_firm_that_was_never_offered_is_not_an_answer():
    """The wrong answer this exists to stop. Offered Abbott Laboratories and Abbott's
    Compounding Pharmacy, a user replying "Abbott Molecular" — in NEITHER — was read as
    option 1 and would have been handed Abbott Laboratories' recall count."""
    c = conversation({"Abbott Molecular": FakeGate(question="q", answers_clarification=True,
                                                   chosen_option=1)})
    c.ask("how many recalls does Abbott have", "t")
    out = c.reply("Abbott Molecular", "t")
    assert out["abandoned"] is True
    assert "resolved" not in out or not out.get("resolved")


def test_abandoning_the_clarification_is_allowed():
    """"never mind, show me shortages instead" must keep working. `Command(resume=...)` hands
    the value straight to the paused node, so without the gate classifying it first the
    linker would read that as a choice of firm."""
    c = conversation({"never mind, shortages for Hospira":
                      FakeGate(question="shortages for Hospira", mentions=["Hospira"])})
    c.ask("how many recalls does Abbott have", "t")
    out = c.reply("never mind, shortages for Hospira", "t")
    assert out["abandoned"] is True
    assert out["question"] == "never mind, shortages for Hospira"


def test_abandoning_ends_the_run_rather_than_looping():
    """A real bug, caught by running it. Routing back to the gate inside a resume makes the
    NEXT `interrupt()` consume the same reply again, and the run spins to the recursion
    limit. Ending the run and letting the caller start a fresh turn is the fix."""
    c = conversation({"something else entirely": FakeGate(question="something else entirely")})
    c.ask("how many recalls does Abbott have", "t")
    out = c.reply("something else entirely", "t")      # must return, not raise
    assert out["paused"] is False


# ---------------------------------------------------------------- the discriminating check
def test_only_words_that_DISCRIMINATE_count():
    """"abbott" is in every option, so matching on it would make any reply mentioning the
    shared name look like an answer."""
    assert not reply_matches_option("abbott", OPTIONS, 0)
    assert reply_matches_option("Abbott Laboratories", OPTIONS, 0)
    assert not reply_matches_option("Abbott Laboratories", OPTIONS, 1)


def test_a_positional_reply_is_trusted():
    assert reply_matches_option("the first one", OPTIONS, 0)
    assert reply_matches_option("2", OPTIONS, 1)


def test_an_out_of_range_choice_is_never_applied():
    assert not reply_matches_option("the first one", OPTIONS, 5)
    assert not reply_matches_option("anything", [], 0)
