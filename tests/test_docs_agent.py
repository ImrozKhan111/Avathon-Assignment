"""The document executor, and the scoping that a dependency edge exists to provide.

The interesting behaviour is not retrieval — that is tested in `test_retrieval.py` and is
deterministic. It is what happens when an upstream node has named the firms: an unscoped
search over the whole corpus returns a fluent, well-cited answer about the wrong companies,
which is worse than no answer.
"""
from triage.serve.docs_agent import DocsAgent, _identifying


class _FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.queries: list[str] = []

    def search(self, question, k=8, pool=40, doc_types=None):
        self.queries.append(question)
        return self.hits[:k]


def _hit(cid, registrant):
    return {"chunk_id": cid, "registrant": registrant, "doc_type": "supply_agreement",
            "heading": "", "text": "", "title": "", "doc_id": "d", "source_url": ""}


def test_unscoped_search_returns_the_top_hits():
    r = _FakeRetriever([_hit("c1", "Teva"), _hit("c2", "Pfizer")])
    out = DocsAgent(r, k=2).run("what is the cure period")
    assert [h["chunk_id"] for h in out["citations"]] == ["c1", "c2"]
    assert out["trace"]["scoped_to"] == []


def test_scoping_discards_hits_from_other_firms():
    r = _FakeRetriever([_hit("teva", "TEVA PHARMACEUTICAL INDUSTRIES LTD"),
                        _hit("pfizer", "PFIZER INC  (PFE)")])
    out = DocsAgent(r, k=2).run("termination", registrants=["Pfizer Inc."])
    assert [h["chunk_id"] for h in out["citations"]] == ["pfizer"]
    assert out["trace"]["scope_matched"] is True


def test_scope_names_the_firms_in_the_query_too():
    """Filtering alone only removes from what retrieval already surfaced. If the firm is
    never in the query, the passage that mentions it may not be in the pool to filter."""
    r = _FakeRetriever([_hit("p", "PFIZER INC")])
    DocsAgent(r).run("termination rights", registrants=["Pfizer Inc."])
    assert "Pfizer" in r.queries[0] and "termination rights" in r.queries[0]


def test_a_scope_that_matches_nothing_returns_nothing():
    """The failure the edge exists to prevent. Falling back to unscoped hits here would
    answer about other companies without saying so."""
    r = _FakeRetriever([_hit("teva", "TEVA PHARMACEUTICAL INDUSTRIES LTD")])
    out = DocsAgent(r).run("termination", registrants=["Acme Compounding LLC"])
    assert out["citations"] == []
    assert out["trace"]["scope_matched"] is False


def test_legal_boilerplate_is_not_an_identifying_token():
    """Without this, "Pharmaceuticals" alone matches every registrant in the corpus and the
    scope silently becomes a no-op."""
    assert _identifying("Hikma Pharmaceuticals USA, Inc.") == {"hikma"}
    assert not _identifying("Inc. LLC Holdings Limited")


def test_matching_survives_the_registrar_writing_the_name_differently():
    """EDGAR files "PFIZER INC  (PFE)  (CIK 0000078003)"; FDA publishes "Pfizer Inc.".
    Exact equality finds nothing, which is why matching is on identifying tokens."""
    assert _identifying("PFIZER INC  (PFE)") & _identifying("Pfizer Inc.")


def test_parent_company_tokens_also_match():
    """FDA states the corporate parent only in prose: "Hospira, Inc., a Pfizer Company".
    That makes Pfizer's filings reachable from a Hospira scope — usually right, since the
    parent is who files, but it is a widening and worth seeing in the trace."""
    assert "pfizer" in _identifying("Hospira, Inc., a Pfizer Company")


# ---------------------------------------------------------------- mention-level scoping
def test_without_a_connection_mention_scoping_is_simply_off(con):
    """Not an error — the agent still works, it just falls back to name matching. Which is
    why a missing connection went unnoticed: the branch that needs it was unreachable and
    nothing failed, the answers were merely about the wrong companies."""
    r = _FakeRetriever([_hit("c1", "Teva")])
    out = DocsAgent(r, k=1).run("supply terms", firm_ids=["FIRM-baxter-healthcare"])
    assert out["trace"].get("scoped_by") != "mentions"


def test_with_a_connection_it_scopes_by_who_the_passage_is_about(con):
    """The whole point of the mention table: Baxter is named in 91 passages and filed none
    of the documents, so scoping on the filer could never reach it."""
    from triage.build import mentions
    r = _FakeRetriever([_hit("CONTRACT-X#001", "Some Other Filer"), _hit("c2", "Teva")])
    out = DocsAgent(r, k=2, con=con).run("supply terms",
                                         firm_ids=["FIRM-baxter-healthcare"])
    assert out["trace"]["scoped_by"] == "mentions"


def test_a_firm_named_in_no_passage_returns_nothing_rather_than_anything(con):
    r = _FakeRetriever([_hit("c1", "Teva")])
    out = DocsAgent(r, k=1, con=con).run("supply terms", firm_ids=["FIRM-does-not-exist"])
    assert out["citations"] == [] and out["trace"]["scope_matched"] is False
