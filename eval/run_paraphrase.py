"""Does the dense half of retrieval earn its dependency?

    python -m eval.run_paraphrase

Free and deterministic once the vectors are built: no API, no key. Compares BM25, LSA, the
sentence embedder, and the two fusions, on questions written to share no vocabulary with the
passage that answers them.
"""
from __future__ import annotations
import re
import sys

from triage.core import db, retrieval
from eval.paraphrase_cases import PARAPHRASE_CASES
from eval.harness import guard

K = 5


def _texts(con) -> dict:
    """The passage text is the ground truth here. Headings would be better — they are the
    document's own label rather than a phrase someone chose — but an Item 1A extract is
    flattened prose and declares none, so a distinctive phrase in the body is what is left.
    Each pattern is checked against the corpus to match only a handful of chunks."""
    return {a: b or "" for a, b in con.execute("SELECT chunk_id, text FROM chunks")}


@guard
def main() -> int:
    con = db.connect()
    texts = _texts(con)
    lsa = retrieval.Retriever(con).lsa
    # Loaded explicitly rather than taken off a Retriever: `Retriever` falls back to LSA when
    # no dense index is supplied, so asking it for "the dense one" would silently compare LSA
    # against itself — which is exactly what this eval exists to tell apart.
    try:
        from triage.serve import embedder
        dense = embedder.Embedded() if embedder.available() else None
    except ImportError:
        dense = None
    if dense is None:
        print("PARAPHRASE RETRIEVAL\n  no embedding index — run `python -m data.embed`.")
        return 1
    named = "embeddings"

    def hit(ids, pat):
        return any(re.search(pat, texts.get(c, "")) for c in ids)

    modes = {
        "bm25": lambda q: [c for c, _ in retrieval.search_bm25(con, q, K)],
        "lsa": lambda q: [c for c, _ in lsa.search(q, K)],
        named.lower(): lambda q: [c for c, _ in dense.search(q, K)],
        "bm25+lsa": lambda q: [c for c, _ in retrieval.rrf(
            retrieval.search_bm25(con, q, K), lsa.search(q, K))][:K],
        f"bm25+{named.lower()}": lambda q: [c for c, _ in retrieval.rrf(
            retrieval.search_bm25(con, q, K), dense.search(q, K))][:K],
    }

    # The reranker is measured here rather than assumed, and it is the reason it ships
    # DEFAULT OFF. A cross-encoder is the textbook step after fusion; on this corpus it moves
    # nothing at the k the document agent uses. Reordering a shortlist cannot reach a passage
    # that never made the shortlist, and two of these six sit outside the top 30 entirely.
    from triage.serve import reranker
    if reranker.available():
        texts = {a: b for a, b in con.execute("SELECT chunk_id, text FROM chunks")}
        POOL = 30

        def _reranked(q):
            pool = [c for c, _ in retrieval.rrf(retrieval.search_bm25(con, q, POOL),
                                                dense.search(q, POOL))][:POOL]
            hits = [{"chunk_id": c, "text": texts.get(c, "")} for c in pool]
            return [h["chunk_id"] for h in reranker.rerank(q, hits, K, min_score=None)]

        modes[f"bm25+{named.lower()}+rerank"] = _reranked

    print("PARAPHRASE RETRIEVAL")
    print(f"  ground truth: a distinctive phrase in the answering passage. recall@{K}.\n")
    scores = {}
    for name, fn in modes.items():
        scores[name] = sum(hit(fn(q), pat) for q, pat in PARAPHRASE_CASES)
    for name, n in scores.items():
        bar = "#" * n
        print(f"  {name:<24}{n}/{len(PARAPHRASE_CASES)}  {bar}")

    best = max(scores.values())
    fused = scores.get(f"bm25+{named.lower()}", 0)
    print()
    rr = scores.get(f"bm25+{named.lower()}+rerank")
    if rr is not None:
        verdict = ("earns nothing here" if rr <= fused
                   else f"adds {rr - fused} of {len(PARAPHRASE_CASES)}")
        print(f"  cross-encoder rerank {verdict} — it ships default off for that reason.")
    if fused < scores["bm25"]:
        print("  the dense half is HURTING: fusing it scores below BM25 alone.")
    elif fused == scores["bm25"]:
        print("  the dense half is not earning its dependency on these cases.")
    else:
        print(f"  fusion beats BM25 alone by {fused - scores['bm25']} of "
              f"{len(PARAPHRASE_CASES)} — the dense half is doing work.")
    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
