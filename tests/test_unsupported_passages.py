"""Retrieval always returns its best k. Somebody has to say when none of them fit.

THE DEFECT. RRF ranks and a cross-encoder scores; neither can abstain, because both are
ordering functions. So a document node comes back full of passages about the right company
and the wrong subject, the answer cites them correctly, and it reads as evidence. That is
worse than a refusal and worse than the empty case, which at least announces itself.

The empty case is covered by `empty_node_caveat`. This is the other half: retrieval that
returned something, none of it relevant.

WHY THE SYNTHESIZER MAKES THE CALL. It is the only stage holding the question and the
passages at once, and it must already decide what they say to write anything at all. The
judgement is about the EVIDENCE and is made before the prose exists — not a model grading
its own answer, which would be the judge-marks-own-homework problem. It is the document side
of the SQL agent's `answerable`, and it costs no extra call.
"""
from triage.serve.synthesizer import Synthesizer, unsupported_passages_caveat

CITED = [{"chunk_id": "c1", "text": "..."}]


class _Parsed:
    def __init__(self, ok=True, note=""):
        self.passages_answer_question = ok
        self.unsupported_note = note


# ---------------------------------------------------------------- the caveat
def test_off_subject_passages_are_declared():
    note = unsupported_passages_caveat(CITED, _Parsed(False, "nothing about sterility"))
    assert "do not answer what was asked" in note
    assert "nothing about sterility" in note


def test_it_says_why_they_were_cited_at_all():
    """A reader seeing citations under a warning needs to know they are search output, not
    support — otherwise the citations undercut the caveat."""
    note = unsupported_passages_caveat(CITED, _Parsed(False, "x"))
    assert "what the search returned" in note
    assert "treat that part as unanswered" in note


def test_relevant_passages_get_no_caveat():
    assert unsupported_passages_caveat(CITED, _Parsed(True)) == ""


def test_no_passages_means_nothing_to_misjudge():
    """The empty case belongs to `empty_node_caveat`. Firing both would tell the reader twice
    and imply two different problems."""
    assert unsupported_passages_caveat([], _Parsed(False, "x")) == ""


def test_a_missing_note_still_produces_a_usable_warning():
    note = unsupported_passages_caveat(CITED, _Parsed(False, ""))
    assert "do not answer what was asked" in note


# ---------------------------------------------------------------- end to end
def _synth(flag, note):
    class _LLM:
        def json(self, system, user, schema, effort=None):
            return {"answer": "Endo discusses supply risk.", "tables_used": [],
                    "citations_used": ["c1"], "passages_answer_question": flag,
                    "unsupported_note": note}
    return Synthesizer(_LLM()).run("q", {}, CITED, failures={})


def test_the_caveat_survives_synthesis():
    """Appended after substitution, so the model that wrote a confident paragraph cannot
    reword or drop the sentence contradicting it."""
    out = _synth(False, "asked about sterility, passages are about pricing")
    assert "do not answer what was asked" in out["answer"]
    assert out["trace"]["unsupported_passages_caveat"] is True


def test_the_judgement_is_recorded_even_when_it_passes():
    """It belongs in the trace either way: "the model said these were relevant" is the thing
    a reviewer needs to see when an answer turns out to be wrong."""
    out = _synth(True, "")
    assert out["trace"]["passages_answer_question"] is True
    assert "unsupported_passages_caveat" not in out["trace"]
