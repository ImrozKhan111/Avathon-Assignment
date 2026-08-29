"""Answering a clarification, on the NON-suspended path.

`tests/test_conversation.py` covers the graph that genuinely suspends and resumes. This
covers the same rule applied inline, where the run was never paused — both share
`conversation.reply_matches_option`, so they cannot disagree about whether a reply named the
option it claims.

The old path sent the reply back through as a fresh question: "the first one" had to be
reframed into a whole question, re-planned and re-run — four model calls to apply one word,
and it only worked at all if the gate reconstructed the question correctly.

The gate still runs first, and that is deliberate rather than leftover: "never mind, show me
shortages instead" has to keep working, and it only does while every reply passes the
guardrail before anything is resumed.
"""
import pytest

from triage.serve.conversation import reply_matches_option as _reply_matches_option
from triage.core.linker import Resolution

OPTIONS = [{"firm_id": "F1", "name": "Abbott Laboratories"},
           {"firm_id": "F2", "name": "Abbott's Compounding Pharmacy, Inc."}]


# ---------------------------------------------------------------- the safety check
def test_naming_a_firm_that_was_never_offered_is_not_an_answer():
    """The wrong answer this check exists for. Offered Abbott Laboratories and Abbott's
    Compounding Pharmacy, a user replying "Abbott Molecular" — a firm in NEITHER — had it
    read as option 1, and would have been given Abbott Laboratories' recall count as though
    they had asked for it. Silently answering about the wrong company is the failure the
    whole system is arranged to prevent."""
    assert not _reply_matches_option("Abbott Molecular", OPTIONS, 0)
    assert not _reply_matches_option("Abbott Molecular", OPTIONS, 1)


def test_naming_the_option_that_was_offered_is_an_answer():
    assert _reply_matches_option("Abbott Laboratories", OPTIONS, 0)
    assert _reply_matches_option("the compounding one", OPTIONS, 1)


def test_naming_one_option_does_not_authorise_the_other():
    assert not _reply_matches_option("Abbott Laboratories", OPTIONS, 1)


def test_a_positional_reply_is_trusted_because_there_is_nothing_to_check_it_against():
    """"the first one" shares no word with any option and is unambiguous anyway."""
    assert _reply_matches_option("the first one", OPTIONS, 0)
    assert _reply_matches_option("2", OPTIONS, 1)


def test_only_DISCRIMINATING_words_count():
    """"abbott" appears in every option, so it proves nothing about which was meant. Matching
    on it would make any reply mentioning the shared name look like an answer."""
    assert not _reply_matches_option("abbott", OPTIONS, 0)


def test_no_options_is_never_a_match():
    """An unmatched mention offers no choices — there is nothing to have picked."""
    assert not _reply_matches_option("anything", [], 0)


# ---------------------------------------------------------------- the resumed resolution
def test_a_user_choice_is_recorded_as_resolved_not_as_a_guess():
    """Score 1.0 and one candidate, because that is the truth of it: a person picked this
    firm, so there is no ambiguity left to represent and nothing downstream should treat it
    as a match the system made."""
    r = Resolution.chosen("Abbott", "F1", "Abbott Laboratories")
    assert r.resolved() == [("F1", "Abbott")]
    assert r.needs_user() == []
    assert r.mentions[0].candidates[0].how[0][0] == "user"


def test_the_gate_carries_the_decision_to_the_caller():
    """It is on the result rather than buried in the raw JSON because the caller ACTS on it:
    it is the difference between resuming and re-running from the planner."""
    from triage.serve.gate import GateResult
    g = GateResult(original="the first one", normalized="the first one", question="q",
                   answers_clarification=True, chosen_option=1)
    assert g.as_trace()["answers_clarification"] is True
    assert g.as_trace()["chosen_option"] == 1
