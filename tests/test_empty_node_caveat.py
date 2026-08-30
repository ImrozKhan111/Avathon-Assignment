"""An answer built on half a question has to say which half.

THE DEFECT. `failures` holds nodes that RAISED. A node that ran cleanly and returned zero
rows or zero passages is not a failure — the query was valid, the retrieval was valid, and
the answer was genuinely empty — so it appeared in no failure map and never reached the
synthesis prompt. Ask "how many recalls has Endo had since 2024 and what does its 10-K say
about manufacturing risk", have the SQL half return 11 and the document half return nothing,
and synthesis was handed the 11 with no indication the other half came back empty.

The citation check already stops a fabricated source. Nothing stopped an answer that simply
did not mention the half it could not support, which reads as though both halves agreed —
the same wrong-companies failure one step quieter.

The planner gets ONE replan at this (`cli.replan_feedback`), because an empty result usually
means the plan asked the wrong executor. This covers what happens when that attempt does not
fix it.
"""
from triage.serve.synthesizer import build_user_prompt, empty_node_caveat

DOCS = [{"id": "n2", "kind": "docs", "question": "what does Endo's 10-K say about supply"}]
SQL = [{"id": "n1", "kind": "sql", "question": "recalls for Endo since 2024"}]


# ---------------------------------------------------------------- the prompt
def test_an_empty_node_is_named_in_the_prompt():
    p = build_user_prompt("q", {"n1": [{"n": 11}]}, [], None, DOCS)
    assert "SEARCHED AND FOUND NOTHING" in p
    assert "what does Endo's 10-K say about supply" in p


def test_the_prompt_says_unanswered_rather_than_absent():
    """"We found no evidence" is a claim about the world. "We did not find anything" is a
    claim about the search. Only the second one is true."""
    p = build_user_prompt("q", {"n1": [{"n": 11}]}, [], None, DOCS)
    assert "UNANSWERED" in p
    assert "do not let the rest of the answer imply it was covered" in p


def test_nothing_is_added_when_every_node_returned_something():
    p = build_user_prompt("q", {"n1": [{"n": 11}]}, [{"chunk_id": "c1"}], None, [])
    assert "SEARCHED AND FOUND NOTHING" not in p


# ---------------------------------------------------------------- the caveat
def test_the_caveat_names_the_question_that_went_unanswered():
    note = empty_node_caveat(DOCS)
    assert "what does Endo's 10-K say about supply" in note
    assert "the documents" in note


def test_the_caveat_distinguishes_which_side_was_empty():
    assert "the documents" in empty_node_caveat(DOCS)
    assert "the tables" in empty_node_caveat(SQL)
    both = empty_node_caveat(DOCS + SQL)
    assert "the tables or the documents" in both


def test_an_empty_search_is_not_reported_as_a_negative_finding():
    """The distinction the caveat exists to hold. Zero passages means we did not find it,
    not that the filing is silent on it — and a reader cannot tell those apart from prose."""
    note = empty_node_caveat(DOCS)
    assert "unanswered rather than answered in the negative" in note


def test_no_empty_nodes_means_no_caveat():
    assert empty_node_caveat([]) == ""
    assert empty_node_caveat(None) == ""


# ---------------------------------------------------------------- end to end
def test_the_caveat_survives_synthesis(monkeypatch):
    """Appended AFTER substitution, so a model that wrote a confident paragraph cannot
    reword, drop or contradict it — the same reason figures are substituted rather than
    written."""
    from triage.serve.synthesizer import Synthesizer

    class _LLM:
        def json(self, system, user, schema, effort=None):
            return {"answer": "Endo had 11 recalls since 2024.",
                    "tables_used": [], "citations_used": []}

    out = Synthesizer(_LLM()).run("q", {"n1": [{"recall_count": 11}]}, [],
                                  failures={}, found_nothing=DOCS)
    assert "Not answered" in out["answer"]
    assert out["trace"]["empty_node_caveat"] is True
