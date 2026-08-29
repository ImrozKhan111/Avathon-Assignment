"""Does the dense half of retrieval earn its dependency?

    python -m eval.run_paraphrase

Free and deterministic once the vectors are built: no API, no key. Compares BM25, LSA, the
sentence embedder, and the two fusions, on questions whose answering section is known from the
document's own headings.
"""
from __future__ import annotations
import re
import sys

from triage.core import db, retrieval
from eval.paraphrase_cases import PARAPHRASE_CASES
from eval.harness import guard

K = 5


def _heads(con) -> dict:
    return {a: (b or "").upper() for a, b in con.execute("SELECT chunk_id, heading FROM chunks")}


@guard
def main() -> int:
    con = db.connect()
    heads = _heads(con)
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
        return any(re.search(pat, heads.get(c, "")) for c in ids)

    modes = {
        "bm25": lambda q: [c for c, _ in retrieval.search_bm25(con, q, K)],
        "lsa": lambda q: [c for c, _ in lsa.search(q, K)],
        named.lower(): lambda q: [c for c, _ in dense.search(q, K)],
        "bm25+lsa": lambda q: [c for c, _ in retrieval.rrf(
            retrieval.search_bm25(con, q, K), lsa.search(q, K))][:K],
        f"bm25+{named.lower()}": lambda q: [c for c, _ in retrieval.rrf(
            retrieval.search_bm25(con, q, K), dense.search(q, K))][:K],
    }

    print("PARAPHRASE RETRIEVAL")
    print(f"  ground truth: the answering chunk's own section heading. recall@{K}.\n")
    scores = {}
    for name, fn in modes.items():
        scores[name] = sum(hit(fn(q), pat) for q, pat in PARAPHRASE_CASES)
    for name, n in scores.items():
        bar = "#" * n
        print(f"  {name:<18}{n}/{len(PARAPHRASE_CASES)}  {bar}")

    best = max(scores.values())
    fused = scores.get(f"bm25+{named.lower()}", 0)
    print()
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
