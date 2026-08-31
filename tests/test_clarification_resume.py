"""The rules that decide whether a reply answers the clarification we asked.

`tests/test_conversation.py` drives the whole graph. This pins the two matching rules it
uses, which are the parts that decide whether a person's reply is applied or re-asked.

The old path sent the reply back through as a fresh question: "the first one" had to be
reframed into a whole question, re-planned and re-run — four model calls to apply one word,
and it only worked at all if the gate reconstructed the question correctly. The run is now
suspended at the linker and resumed there.

The gate still sees every reply first, and that is deliberate rather than leftover: "never
mind, show me shortages instead" has to keep working, and it only does while every reply
passes the guardrail before anything is resumed.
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


# ---------------------------------------------------------------- clicking a button
# Found live, in the UI, on the first question of a demo: offered "Abbott Laboratories" and
# "Abbott's Compounding Pharmacy", clicking the first sent "Abbott Laboratories" back — and
# the gate classified it as a NEW question. It re-entered the linker as a fresh surface, and
# "laboratories" then matched on its own, so the system asked AGAIN with a wider list:
# International Laboratories, Medical Products Laboratories, Mylan Lab. The user is offered
# firms they never asked about, in answer to a choice they already made.
#
# The gate is stable on that input when re-run, which is the point: it was right almost every
# time, and "almost" is invisible until it happens in front of someone. A choice rendered as
# a button is not a question needing classification, so it no longer depends on a model call.
from triage.serve.conversation import option_named_outright as _option_named_outright


def test_a_reply_that_is_exactly_one_option_needs_no_model():
    assert _option_named_outright("Abbott Laboratories", OPTIONS) == 0
    assert _option_named_outright("Abbott's Compounding Pharmacy, Inc.", OPTIONS) == 1


def test_case_and_punctuation_do_not_matter():
    assert _option_named_outright("abbott laboratories", OPTIONS) == 0


def test_a_reply_matching_BOTH_options_chooses_neither():
    """"Abbott" is a subset of both names — which is the ambiguity we asked about. Picking
    the first would answer the question the clarification exists to avoid."""
    assert _option_named_outright("Abbott", OPTIONS) is None


def test_a_question_that_merely_CONTAINS_an_option_is_left_to_the_gate():
    """The reply has to be nothing but the name. "What about Abbott Laboratories' shortages"
    is a new question that happens to name a firm, and treating it as a click would answer
    about recalls instead — silently substituting our question for theirs."""
    assert _option_named_outright(
        "what about Abbott Laboratories' shortages", OPTIONS) is None


def test_positional_replies_still_go_through_the_gate():
    """They name no option, so there is nothing deterministic to match. "The first one" is
    exactly what the gate's classification is for."""
    for reply in ("the first one", "1", "the second please", ""):
        assert _option_named_outright(reply, OPTIONS) is None
