"""Embed the corpus for the dense half of retrieval. Opt-in, and separate from the build.

WHY NOT IN `data.build`. The build's invariant is that it runs on four packages and no
network, and `tests/test_module_map.py` enforces it by walking the import graph. Embedding
needs sentence-transformers, which brings torch and 27 other packages. Folding it in would
have made the build's dependency set a function of what the question path wants — so it is a
separate command, in the same way the fetchers are.

The OUTPUT is committed (`data/chunk_vectors.npz`, 0.65 MB), so this runs when the corpus
changes, not on a clean clone. With no vectors and no model, retrieval falls back to LSA:
worse on paraphrased questions, measurably, rather than broken. `python -m eval.run_paraphrase`
is the measurement — BM25+LSA scores 1/6 at recall@5 where BM25+embeddings scores 3/6.

    python -m data.embed
"""
from __future__ import annotations
import sys

from triage.core import db


def main() -> int:
    try:
        from triage.serve import embedder
    except ImportError:
        print("  sentence-transformers is not installed; nothing to do.\n"
              "  pip install sentence-transformers, or leave it and retrieval uses LSA.")
        return 1
    rows = db.connect().execute("SELECT chunk_id, text FROM chunks").fetchall()
    path = embedder.build_vectors([r[0] for r in rows], [r[1] for r in rows])
    import os
    print(f"  embedded {len(rows):,} chunks -> {os.path.relpath(path)} "
          f"({os.path.getsize(path) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
