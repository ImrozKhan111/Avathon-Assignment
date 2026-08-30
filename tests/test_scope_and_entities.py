"""Two wrong answers, found by checking a working question rather than a failing one.

Both came from the same place: the system was precise about something the user did not ask
about, and said nothing about the gap.
"""
import sqlite3

import pytest

from triage.core import db
from triage.serve.docs_agent import DocsAgent
from triage.serve.synthesizer import related_entity_caveat


@pytest.fixture()
def con():
    return db.connect()


# ---------------------------------------------------------------- scope: about vs by
class _Retriever:
    """Returns every chunk, so the SCOPE is what decides — not the ranking."""

    def __init__(self, ids):
        self.ids = ids

    def search(self, question, k=30):
        # Every chunk, ignoring k: the real retriever ranks first and the agent scopes after,
        # so a fake that truncates would test the truncation rather than the scope.
        return [{"chunk_id": c, "score": 1.0} for c in self.ids]


def test_a_firm_that_filed_documents_is_answered_from_ITS_OWN(con):
    """Asked what PFIZER's risk disclosures say, retrieval returned passages from Teva's and
    Viatris's 10-Ks — both name "Pfizer Injectables" as a competitor, so both were eligible
    under mention-scoping. The answer then attributed Teva's words to Pfizer, in prose, with
    a citation. Authorship has to win where it exists."""
    every = [r[0] for r in con.execute("SELECT chunk_id FROM chunks")]
    out = DocsAgent(_Retriever(every), k=5, con=con).run(
        "supply chain risk", firm_ids=["FIRM-pfizer"])
    assert out["trace"]["scoped_by"] == "authorship"
    for c in out["citations"]:
        owner = con.execute("""SELECT d.firm_id FROM chunks ch JOIN documents d
                               ON d.doc_id = ch.doc_id WHERE ch.chunk_id = ?""",
                            (c["chunk_id"],)).fetchone()[0]
        assert owner == "FIRM-pfizer", f"{c['chunk_id']} was filed by {owner}"


def test_a_firm_that_filed_NOTHING_still_reaches_passages_about_it(con):
    """The case mention-scoping exists for, and which authorship must not break. Sandoz files
    nothing in this corpus but is NAMED in other companies' risk factors, so filer-scoping
    alone would return nothing and the answer would be about whoever else ranked well."""
    every = [r[0] for r in con.execute("SELECT chunk_id FROM chunks")]
    out = DocsAgent(_Retriever(every), k=5, con=con).run(
        "supply disruption", firm_ids=["FIRM-sandoz-inc"])
    assert out["trace"]["scoped_by"] == "mentions"
    assert out["citations"]


def test_authorship_scope_is_narrower_than_mention_scope(con):
    """The two are genuinely different sets, which is why choosing between them matters."""
    from triage.core.graph import GraphStore
    agent = DocsAgent(_Retriever([]), k=5, con=con)
    mentions = GraphStore(con).chunks_for(["FIRM-pfizer"])
    authored = agent._authored_chunks(["FIRM-pfizer"])
    assert authored and mentions
    assert authored - mentions or mentions - authored


# ---------------------------------------------------------------- entity vs group
def test_a_parent_company_answer_names_what_it_left_out(con):
    """"How many recalls does Pfizer have" resolved to PFIZER, INC and returned 123 — correct
    for the legal entity. Hospira is recorded as "a Pfizer Company" with 161 recalls and 195
    shortages of its own. Precise, and wrong for anyone asking about Pfizer as a supplier."""
    note = related_entity_caveat(con, [("FIRM-pfizer", "Pfizer")])
    assert "PFIZER, INC alone" in note
    assert "Hospira" in note and "161 recalls" in note


def test_a_firm_with_no_subsidiaries_gets_no_note(con):
    """It fires from the DECLARED `parent` column, which only 7 firms have — so it means
    something when it appears, rather than being boilerplate on every answer."""
    assert related_entity_caveat(con, [("FIRM-baxter-healthcare", "Baxter")]) == ""


def test_no_resolved_firm_means_no_note(con):
    assert related_entity_caveat(con, []) == ""
