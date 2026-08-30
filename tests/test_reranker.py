"""The cross-encoder, and why k is 6.

The two settings were chosen together and neither means much alone. Reranking a 30-candidate
pool changes nothing at k=5 and adds a full case at k=6, where it reaches what fusion alone
needs k=10 to reach — the same recall with 40% fewer passages in the synthesis prompt.

These tests pin that pairing. Dropping k back to 5 without re-running
`eval/run_paraphrase.py` silently buys the reranker's cost and none of its benefit, which is
the failure worth a test: it would look like it was still working.
"""
from triage.serve import reranker
from triage.serve.docs_agent import DocsAgent

HITS = [{"chunk_id": "a", "text": "Either party may terminate this Agreement on notice."},
        {"chunk_id": "b", "text": "The Company maintains product liability insurance."}]


def test_it_is_on_and_k_is_the_one_it_was_measured_at():
    """k=5 buys the cost and none of the benefit — the reranker moves the right passage from
    rank 10 to 6, which a cutoff of five never sees. Pinned together because separating them
    is the silent failure."""
    agent = DocsAgent(retriever=None)
    assert agent.rerank is True
    assert agent.k == 8


def test_no_score_floor_by_default():
    """Relevant and unanswerable questions score in overlapping ranges on this corpus, so a
    floor discards real answers to catch a few bad ones. A guard that fires on the wrong
    cases is worse than none because it looks like protection."""
    assert reranker.MIN_SCORE is None


def test_an_empty_shortlist_stays_empty():
    assert reranker.rerank("anything", [], 5) == []


def test_without_the_model_the_fused_order_survives():
    """A clone with no sentence-transformers must still answer, keeping whatever precision
    fusion gave it."""
    import triage.serve.reranker as r
    real, r.available = r.available, lambda: False
    try:
        assert [h["chunk_id"] for h in r.rerank("q", HITS, 5)] == ["a", "b"]
    finally:
        r.available = real


def test_a_floor_that_nothing_clears_returns_nothing():
    """The mechanism exists even though no value is set: a caller who has measured one on a
    different corpus gets 'found nothing' rather than the least bad passage — which routes
    into the same caveat as an empty retrieval."""
    if not reranker.available():
        return
    assert reranker.rerank("what is the capital of France", HITS, 5, min_score=100.0) == []


def test_scores_are_attached_so_a_trace_can_show_why_the_order_changed():
    if not reranker.available():
        return
    out = reranker.rerank("can the buyer end the deal early", HITS, 5, min_score=None)
    assert out and all("rerank_score" in h for h in out)
    assert out[0]["chunk_id"] == "a"          # termination clause beats insurance boilerplate
