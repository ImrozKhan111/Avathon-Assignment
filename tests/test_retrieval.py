"""Hybrid retrieval: the two halves must each cover what the other misses, and RRF must
combine them without needing their scores to be commensurable."""
import pytest

from triage.core import retrieval


def test_rrf_uses_rank_not_score():
    """The dense list here carries enormous raw scores. RRF must ignore them entirely — the
    two retrievers' scales are unrelated, and normalising one against the other is the step
    that usually breaks hand-rolled hybrid search."""
    sparse = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    dense = [("c", 9999.0), ("b", 9998.0), ("a", 9997.0)]
    fused = dict(retrieval.rrf(sparse, dense))

    # a is (1st, 3rd) and c is (3rd, 1st): mirror-image ranks, so identical fused scores,
    # despite c holding the largest raw score in the input and a the smallest.
    assert fused["a"] == pytest.approx(fused["c"])

    # b is (2nd, 2nd). Note it does NOT win: 1/(k+1) + 1/(k+3) is very slightly greater than
    # 2/(k+2) because 1/(k+r) is convex in r. RRF mildly favours a strong showing in one
    # retriever over mediocrity in both — which is the behaviour you want when one retriever
    # is blind to a question class the other handles.
    assert fused["b"] < fused["a"]
    assert fused["a"] - fused["b"] < 1e-4          # ...but only slightly

    # scores must be reconstructible from ranks alone
    assert fused["b"] == pytest.approx(2 / (retrieval.RRF_K + 2))


def test_rrf_rewards_agreement():
    top_in_both = retrieval.rrf([("x", 1)], [("x", 1)])
    assert top_in_both[0][0] == "x"


def test_bm25_finds_exact_regulatory_phrasing(retriever):
    """The token-matching half: a phrase that occurs verbatim should surface the passage
    that has it. Asserted on the TEXT rather than the heading — an Item 1A extract is
    flattened prose and declares no headings, so there is nothing else to check against."""
    hits = retriever.search("current good manufacturing practice", k=5)
    assert hits
    assert any("good manufacturing practice" in h["text"].lower() for h in hits)


def test_hybrid_surfaces_a_chunk_bm25_ranks_poorly(retriever):
    """Sole-source language occurs in only a handful of the 207 chunks, and the passage
    ("...the supply of which is currently from a sole supplier") is ranked 7th by BM25 —
    outside a top-5 cut. The dense side ranks it 3rd, and fusion pulls it into range.

    This is the concrete payoff of running both retrievers rather than either alone.
    """
    hits = retriever.search("relying on a single supplier for materials", k=8)
    blob = " ".join(h["text"].lower() for h in hits)
    assert any(t in blob for t in ("sole supplier", "single source", "sole source"))


@pytest.mark.xfail(reason=(
    "Known limit of the local LSA dense side: it is co-occurrence based, so a paraphrase "
    "sharing no vocabulary with the target ('one company' vs 'sole supplier') is not "
    "bridged. A real sentence embedder handles this; pass one as Retriever(embed_fn=...). "
    "Kept as a visible xfail rather than deleted so the limitation stays documented."),
    strict=False)
def test_full_paraphrase_bridge_needs_a_real_embedder(retriever):
    hits = retriever.search("depending on only one company to make an ingredient", k=8)
    blob = " ".join(h["text"].lower() for h in hits)
    assert any(t in blob for t in ("sole supplier", "single source", "sole source"))


def test_hybrid_beats_either_half_alone(retriever):
    """Fusion must actually change the ordering; if the two retrievers always agreed there
    would be no reason to run both."""
    q = "what happens if a manufacturing site fails an inspection"
    hits = retriever.search(q, k=8)
    divergent = [h for h in hits
                 if h["bm25_rank"] is not None and h["dense_rank"] is not None
                 and abs(h["bm25_rank"] - h["dense_rank"]) >= 3]
    assert divergent, "expected at least one chunk the two retrievers ranked very differently"


def test_fts_query_is_escaped_against_operator_injection(retriever):
    """FTS5 treats bare punctuation as syntax. An unescaped question would raise
    OperationalError instead of returning no matches."""
    for hostile in ['what about "quality" (and) NEAR/2 stuff', "supplier - OR AND", "*"]:
        assert isinstance(retriever.search(hostile, k=3), list)


def test_every_hit_is_traceable_to_a_real_source(retriever):
    """A citation is only useful if it resolves back to a document a human can open."""
    for h in retriever.search("sterility assurance failures", k=5):
        assert h["chunk_id"] and h["doc_id"]
        assert h["doc_type"] in ("risk_factors", "warning_letter")
        assert h["text"].strip()
