"""Answer synthesis — prose from the model, numbers from state.

Four validation layers exist upstream to stop the system computing a wrong number. A
synthesiser that retypes results into a sentence hands that guarantee straight back: a model
copying "195" from a table it was shown is a model that can copy "159", and no layer
downstream of it checks prose. So the property under test is not "the answer reads well" —
it is that no figure in the output passed through a model at all.
"""
import pytest

from triage.serve.synthesizer import Answer, Synthesizer, render_table, substitute

from conftest import ScriptedLLM

ROWS = [{"firm": "Hospira, Inc.", "shortage_count": 195},
        {"firm": "Fresenius Kabi", "shortage_count": 181}]


def _answer(text, tables=(), cites=()):
    return {"answer": text, "tables_used": list(tables), "citations_used": list(cites)}


# ---------------------------------------------------------------- substitution
def test_a_placeholder_is_replaced_with_the_real_table():
    out, rep = substitute("Leader first.\n\n{{table:top}}", {"top": ROWS}, [])
    assert "195" in out and "Hospira, Inc." in out
    assert "{{table:top}}" not in out
    assert rep["tables_inserted"] == ["top"]


def test_the_inserted_numbers_come_from_state_not_the_model():
    """The model wrote no digits at all; every figure in the output came out of the rows."""
    model_text = "One firm leads clearly.\n\n{{table:top}}"
    assert not any(ch.isdigit() for ch in model_text)
    out, _ = substitute(model_text, {"top": ROWS}, [])
    assert "195" in out and "181" in out


def test_a_placeholder_for_a_node_that_does_not_exist_is_removed():
    """Left as literal braces it would ship `{{table:ghost}}` to a reader."""
    out, rep = substitute("Text.\n\n{{table:ghost}}", {"top": ROWS}, [])
    assert "{{" not in out and rep["unknown_tables"] == ["ghost"]


def test_table_alignment_survives_the_whitespace_tidying():
    """Citation stripping collapses runs of spaces; tables are column-aligned text. Doing
    the text surgery while the tables are still placeholders is what keeps both correct."""
    out, _ = substitute("Cited [GHOST#1].\n\n{{table:top}}", {"top": ROWS}, [])
    body = [ln for ln in out.splitlines() if "Hospira" in ln][0]
    assert "  " in body                            # padding intact


# ---------------------------------------------------------------- citations
def test_a_hallucinated_citation_is_stripped_but_the_sentence_survives():
    """Validation layer 4, finally used by something. A fabricated source is worse than an
    uncited claim, but the claim itself may still be sound."""
    out, rep = substitute("Breach is covered [REAL#1], with a cure period [FAKE#9].",
                          {}, ["REAL#1"])
    assert "[REAL#1]" in out and "FAKE#9" not in out
    assert "with a cure period." in out            # stranded space cleaned up
    assert rep["hallucinated_citations"] == ["FAKE#9"]


def test_every_citation_is_checked_against_what_retrieval_returned():
    _out, rep = substitute("[A#1] and [B#2] and [C#3].", {}, ["A#1"])
    assert rep["hallucinated_citations"] == ["B#2", "C#3"]


def test_a_real_citation_is_left_alone():
    out, rep = substitute("As stated [DOC#7].", {}, ["DOC#7"])
    assert out == "As stated [DOC#7]."
    assert rep["hallucinated_citations"] == []


# ---------------------------------------------------------------- rendering
def test_nulls_render_as_absent_rather_than_blank():
    """`shortage_reason` is NULL for 1,192 of 1,624 records. "FDA published no reason" and
    "the reason was blank" are different facts, and a reader must see the difference."""
    assert "—" in render_table([{"reason": None}])


def test_long_results_are_truncated_and_say_so():
    out = render_table([{"n": i} for i in range(50)], limit=5)
    assert "and 45 more rows" in out


def test_the_empty_result_is_not_a_blank_answer():
    assert "no rows" in render_table([])


# ---------------------------------------------------------------- the node
def test_a_result_the_model_ignored_is_appended_not_dropped():
    """It is still the answer to a question the user asked. Silently dropping it means the
    model's choice of what to mention decides what the user is allowed to see."""
    llm = ScriptedLLM(_answer("Here is the first.\n\n{{table:a}}"))
    out = Synthesizer(llm).run("q", {"a": ROWS, "b": [{"recall_count": 12}]}, [])
    assert "recall_count" in out["answer"]
    assert out["trace"]["appended_unreferenced"] == ["b"]


def test_failures_are_shown_to_the_model_so_it_can_say_what_is_missing():
    """A partial answer that implies it is complete is worse than one that names the gap."""
    llm = ScriptedLLM(_answer("Partial.\n\n{{table:a}}"))
    Synthesizer(llm).run("q", {"a": ROWS}, [],
                         failures={"docs": {"message": "no join path"}})
    assert "no join path" in llm.calls[0]["payload"]


def test_the_model_is_shown_a_preview_not_the_whole_result():
    llm = ScriptedLLM(_answer("x\n\n{{table:a}}"))
    Synthesizer(llm).run("q", {"a": [{"n": i} for i in range(100)]}, [])
    sent = llm.calls[0]["payload"]
    assert "100 row(s)" in sent and sent.count("\n") < 200


def test_an_empty_result_set_is_stated_not_invented():
    llm = ScriptedLLM(_answer("Nothing matched."))
    Synthesizer(llm).run("q", {}, [])
    assert "NOTHING WAS RETRIEVED" in llm.calls[0]["payload"]


def test_transport_failure_is_transient():
    from triage.core.errors import TransientError
    llm = ScriptedLLM(raises=RuntimeError("connection reset"))
    with pytest.raises(TransientError):
        Synthesizer(llm).run("q", {"a": ROWS}, [])


def test_malformed_synthesis_output_is_transient_not_a_silent_empty_answer():
    from triage.core.errors import TransientError
    llm = ScriptedLLM({"answer": "x"})            # missing required fields
    with pytest.raises(TransientError):
        Synthesizer(llm).run("q", {"a": ROWS}, [])


# ---------------------------------------------------------------- layout
def test_an_inline_placeholder_is_still_given_its_own_block():
    """Found by using the app. The prompt asks for the placeholder on its own line and the
    model does not always oblige; "{{table:x}} recalls are attributed to Hospira" inlined a
    three-line table into a sentence and the last row ran into the prose. Where a table sits
    is a layout decision and must not depend on the model remembering an instruction."""
    out, _ = substitute("{{table:t}} recalls are attributed to Hospira.",
                        {"t": [{"recall_count": 161}]}, [])
    lines = out.splitlines()
    assert "161" in "\n".join(lines)
    trailing = [ln for ln in lines if "recalls are attributed" in ln]
    assert trailing and "161" not in trailing[0]      # prose is on its own line


def test_a_table_that_starts_the_answer_keeps_its_indent():
    """`.strip()` removed the leading spaces of the first table line only, so its header no
    longer lined up with the rows beneath it."""
    out, _ = substitute("{{table:t}}", {"t": [{"shortage_count": 195}]}, [])
    lines = out.splitlines()
    assert lines[0].startswith("  ") and lines[-1].startswith("  ")
    assert len({len(ln) - len(ln.lstrip()) for ln in lines}) == 1   # uniform indent
