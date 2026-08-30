"""The cross-encoder: wired, measured, and off.

It is the textbook step after rank fusion, and on this corpus it moves nothing at the k the
document agent uses — 2/6 either way. These tests pin the wiring rather than the benefit, so
that turning it on later is a config change and not an archaeology exercise, and so the
default cannot drift on without somebody re-running `eval/run_paraphrase.py`.
"""
from triage.serve import reranker
from triage.serve.docs_agent import DocsAgent

HITS = [{"chunk_id": "a", "text": "Either party may terminate this Agreement on notice."},
        {"chunk_id": "b", "text": "The Company maintains product liability insurance."}]


def test_it_is_off_by_default():
    """The measurement did not support switching it on, and a default that quietly drifts is
    how an unmeasured dependency ends up in a system."""
    assert DocsAgent(retriever=None).rerank is False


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
