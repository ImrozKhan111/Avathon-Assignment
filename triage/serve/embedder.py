"""A real sentence embedder for the dense half of retrieval, measured against the alternative.

WHY THIS REPLACED LSA. The dense side was TF-IDF into a truncated SVD, chosen so the build
would need no model and no network. On the 924-chunk corpus that included EX-10 supply
agreements, measured on six paraphrases with the contract heading as ground truth, LSA scored
zero and fusing it with BM25 was WORSE than BM25 alone:

    recall@5     bm25 1/6   lsa 0/6   minilm 2/6   bm25+lsa 1/6   bm25+minilm 3/6

The reason was structural rather than tuning: LSA learns which terms co-occur from the corpus
it is given, and a corpus that size cannot teach it that "can the buyer end the deal early" is
about a TERMINATION clause. A model pretrained on far more text already knows.

WHAT THE CURRENT CORPUS SAYS. The agreements were removed — they predated the FDA feeds by
years — leaving 207 risk-factor passages, and on that corpus the argument no longer measures.
BM25 and MiniLM tie at 3/6 in the top five and fusion scores 2; at k=10 MiniLM edges ahead 4
to 3. One genre and two hundred passages is too small to separate two retrievers, which is
the honest reading rather than evidence either way. Both halves are kept because the cost is
one matmul, and `eval/run_paraphrase.py` is what would say when that stops being true.

WHAT IT COSTS, AND WHERE. `sentence-transformers` pulls torch — 28 packages. So the chunk
vectors are computed at BUILD time and committed (float16; cosine drift 2.4e-07, which is
nothing), and only the QUERY needs the model at serve time. The offline build
therefore stays on its four packages, exactly as with LangGraph, and
`tests/test_module_map.py` enforces that nothing in `core` or `build` imports this module.

WHEN THE MODEL IS ABSENT the system falls back to LSA rather than failing. A clean clone with
no model still answers questions; it answers the paraphrased ones less well, which is a
degradation the eval can see rather than a crash.
"""
from __future__ import annotations
import os

import numpy as np

from .. import ROOT

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTORS = os.path.join(ROOT, "data", "chunk_vectors.npz")

_MODEL = None


def available() -> bool:
    """Whether the committed vectors exist AND the model can be loaded. Both are needed: the
    vectors alone cannot embed a new question."""
    if not os.path.exists(VECTORS):
        return False
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(MODEL)
    return _MODEL


def encode(texts: list[str]) -> np.ndarray:
    """L2-normalised, so a dot product IS cosine similarity and search is one matmul."""
    return np.asarray(_model().encode(list(texts), batch_size=64,
                                      normalize_embeddings=True,
                                      show_progress_bar=False), dtype=np.float32)


def build_vectors(chunk_ids: list[str], texts: list[str], path: str = VECTORS) -> str:
    """Embed the corpus and commit it. Called from the build, never at question time."""
    vecs = encode(texts).astype(np.float16)
    np.savez_compressed(path, ids=np.array(chunk_ids), vecs=vecs)
    return path


class Embedded:
    """Loaded once per process. Holds the committed matrix; embeds only the question."""

    def __init__(self, path: str = VECTORS):
        data = np.load(path, allow_pickle=False)
        self.ids = [str(x) for x in data["ids"]]
        # float16 on disk, float32 in memory: the drift is 2.4e-07 on a unit vector, and the
        # matmul wants float32 anyway.
        self.vecs = data["vecs"].astype(np.float32)

    def search(self, question: str, k: int = 30) -> list[tuple[str, float]]:
        q = encode([question])[0]
        sims = self.vecs @ q
        idx = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in idx]
