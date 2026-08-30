"""A cross-encoder over the fused candidates — the step RRF is not. Measured, and OFF.

WHAT FUSION CANNOT DO. BM25 and the embedder each score a passage against the question
independently, and RRF combines their RANKS. No stage asks "does this passage actually answer
this question", so a chunk can reach the top because both retrievers liked it for reasons
unrelated to what was asked. A cross-encoder reads question and passage TOGETHER and returns
one score for the pair. Recall is fusion's job; precision is meant to be this.

WHAT IT DOES HERE, AND WHY k IS 8. Hit rate over the six paraphrase questions, each
retriever contributing 40 candidates to the fusion, cut to k:

    k             5     6     8    10
    bm25 alone   3/6   3/6   3/6   3/6
    fusion       2/6   2/6   2/6   2/6
    +rerank      2/6   2/6   4/6   4/6

Read the middle row first: fusion on its own is WORSE than BM25 alone, at every k. Read the
third and the pair makes sense. Fusion is a recall move — it widens the candidate net, and
pays for it in precision by promoting things BM25 would not have. The cross-encoder is the
precision move that was missing, and only with both does the system beat plain BM25.

Neither half is worth having alone here, which is why they are configured together. At k=5
or 6 the pairing collapses back to 2/6: the answering passage lands at rank 6 to 8 after
reranking, and a shorter cut never sees it. Lowering k without re-running the eval buys the
cost and none of the benefit.

Read the evidence for what it is: six questions, differences of one or two cases. That is
direction, not proof. It costs ~450ms per document node against a question that spends
10-30s in model calls.

WHY THERE IS NO SCORE FLOOR. The plan was to treat "best candidate below a threshold" as
"found nothing relevant", routing into the same caveat as an empty result. The scores do not
support it. Measured on this corpus, a passage that answers scores anywhere from +3.2 to
-6.8, while questions the corpus genuinely cannot answer score -1.4 ("how many employees does
Pfizer have") to -9.9 ("what is the capital of France"). The distributions overlap almost
completely: any floor that catches the unanswerable also discards real answers. A guard that
fires on the wrong cases is worse than no guard, because it looks like protection.

WHEN THE MODEL IS ABSENT the fused order is returned untouched.
"""
from __future__ import annotations

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

# No floor by default. See the docstring: relevant and unanswerable scores overlap on this
# corpus, so any threshold that catches the second discards the first. The parameter stays so
# a bigger or narrower corpus can be measured again, not because a value is known to work.
MIN_SCORE = None

_MODEL = None


def available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import CrossEncoder
        _MODEL = CrossEncoder(MODEL, max_length=512)
    return _MODEL


def rerank(question: str, hits: list[dict], keep: int,
           min_score: float | None = MIN_SCORE) -> list[dict]:
    """Reorder `hits` by relevance to `question` and cut to `keep`.

    Each surviving hit carries `rerank_score`, so a trace shows why the order changed.

    `min_score` is None by default and the reason is in the module docstring: on this corpus
    the scores of relevant and unanswerable questions overlap, so a floor discards real
    answers to catch a few bad ones. Passing one makes the caller responsible for having
    measured it.
    """
    if not hits or not available():
        return hits[:keep]
    scores = _model().predict([(question, h.get("text") or "") for h in hits])
    scored = sorted(((float(s), h) for s, h in zip(scores, hits)),
                    key=lambda p: -p[0])
    if min_score is not None and scored and scored[0][0] < min_score:
        return []
    return [{**h, "rerank_score": round(s, 3)} for s, h in scored[:keep]]
