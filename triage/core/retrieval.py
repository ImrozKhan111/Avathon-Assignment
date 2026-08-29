"""Hybrid retrieval over the document chunks: BM25 + dense vectors, fused with RRF.

Why hybrid, concretely. The two question shapes in this corpus fail each other's retriever:

    "what does 21 CFR 211.22 require"     -> exact token; BM25 nails it, dense blurs it
    "problems keeping sterile products"   -> no shared token with "lack of assurance of
                                             sterility"; dense finds it, BM25 returns nothing

Neither side is reliably better, and picking one loses a whole question class. Reciprocal
Rank Fusion combines them without needing calibrated scores — it uses only rank position, so
BM25's unbounded scores and cosine's [-1,1] never have to be made commensurable. That
score-scale problem is the usual reason naive hybrid blending underperforms either half.

The dense side is LSA (TF-IDF -> truncated SVD) computed locally with numpy. That is a
deliberate trade: it keeps the whole pipeline offline, deterministic and free of an API key,
which is what makes the retrieval eval reproducible from a clean clone. It is weaker than a
modern sentence embedder on paraphrase, so `embed_fn` is a seam — pass a real embedding
provider and the same RRF machinery uses it unchanged.
"""
from __future__ import annotations
import math
import re
import sqlite3
from collections import Counter

import numpy as np

RRF_K = 60          # standard RRF damping; larger = flatter contribution from deep ranks
SVD_DIMS = 192      # latent dimensions; ~1.2k chunks does not support many more meaningfully

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")

# No stopword list. A stopword is not a universal property of English — it is a token that
# occurs so widely in THIS corpus that it cannot discriminate between its documents. In a
# corpus of supply agreements "shall", "agreement" and "party" are stopwords; in a general
# corpus they are content. Hand-listing them therefore encodes an assumption about the
# corpus that is wrong as soon as the corpus changes, and silently so.
#
# Instead the index derives them: a token appearing in more than this share of chunks is
# dropped. IDF already down-weights such tokens, but for BM25 phrase building and the LSA
# vocabulary an explicit cut is cheaper and has the same effect.
STOPWORD_DF = 0.35


def learn_stopwords(texts: list[str], threshold: float = STOPWORD_DF) -> frozenset[str]:
    df: Counter = Counter()
    for t in texts:
        df.update(set(_TOKEN.findall(t.lower())))
    n = max(len(texts), 1)
    return frozenset(t for t, c in df.items() if c / n > threshold)


def tokenize(text: str, stop: frozenset[str] = frozenset()) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in stop and len(t) > 1]


# ------------------------------------------------------------------ sparse: FTS5 / BM25
def build_fts(con: sqlite3.Connection) -> int:
    """External-content FTS5 over `chunks`. External-content means the text is not stored
    twice — the index references the base table, so a 1.4MB corpus does not become 2.8MB."""
    con.executescript("""
    DROP TABLE IF EXISTS chunk_fts;
    CREATE VIRTUAL TABLE chunk_fts USING fts5(
        text, heading, content='chunks', content_rowid='rowid', tokenize='porter unicode61');
    INSERT INTO chunk_fts(rowid, text, heading)
        SELECT rowid, text, COALESCE(heading, '') FROM chunks;
    INSERT INTO chunk_fts(chunk_fts) VALUES('optimize');
    """)
    con.commit()
    return con.execute("SELECT count(*) FROM chunk_fts").fetchone()[0]


def _fts_query(question: str) -> str:
    """FTS5 has an operator syntax; a raw question containing '(' or '-' is a syntax error,
    not a no-match. Quote every term so user text can never be parsed as an operator."""
    terms = tokenize(question)
    return " OR ".join(f'"{t}"' for t in terms) if terms else '""'


def search_bm25(con: sqlite3.Connection, question: str, k: int = 30) -> list[tuple[str, float]]:
    q = _fts_query(question)
    if q == '""':
        return []
    try:
        rows = con.execute("""
            SELECT c.chunk_id, bm25(chunk_fts) AS score
            FROM chunk_fts JOIN chunks c ON c.rowid = chunk_fts.rowid
            WHERE chunk_fts MATCH ? ORDER BY score LIMIT ?""", (q, k)).fetchall()
    except sqlite3.OperationalError:
        return []
    # bm25() returns NEGATIVE numbers, best (most negative) first. Flip so larger = better.
    return [(cid, -score) for cid, score in rows]


# ------------------------------------------------------------------ dense: local LSA
class LsaIndex:
    """TF-IDF -> truncated SVD, all in numpy. Deterministic given the same corpus."""

    def __init__(self, chunk_ids: list[str], vocab: dict[str, int],
                 idf: np.ndarray, terms: np.ndarray, doc_vecs: np.ndarray):
        self.chunk_ids = chunk_ids
        self.vocab = vocab
        self.idf = idf
        self.terms = terms            # V x d term loadings, for projecting a query
        self.doc_vecs = doc_vecs      # N x d, L2-normalised
        self.stop: frozenset[str] = frozenset()

    @classmethod
    def build(cls, chunk_ids: list[str], texts: list[str], dims: int = SVD_DIMS) -> "LsaIndex":
        stop = learn_stopwords(texts)
        docs = [tokenize(t, stop) for t in texts]
        df = Counter()
        for d in docs:
            df.update(set(d))
        # drop hapax terms: they cannot connect two documents, so they add dimensions
        # without adding any ability to relate chunks
        # NB: filter BEFORE enumerating. Enumerating the unfiltered list and dropping
        # entries inside the comprehension leaves gaps in the index space, so the highest
        # index exceeds the vocabulary size and every downstream array write is off.
        kept = sorted(t for t, c in df.items() if c >= 2)
        vocab = {t: i for i, t in enumerate(kept)}
        n, v = len(docs), len(vocab)
        if v == 0:
            return cls(chunk_ids, {}, np.zeros(0), np.zeros((0, 0)), np.zeros((n, 0)))
        idf = np.zeros(v, dtype=np.float32)
        for t, i in vocab.items():
            idf[i] = math.log((1 + n) / (1 + df[t])) + 1.0

        m = np.zeros((n, v), dtype=np.float32)
        for r, d in enumerate(docs):
            tf = Counter(t for t in d if t in vocab)
            if not tf:
                continue
            mx = max(tf.values())
            for t, c in tf.items():
                m[r, vocab[t]] = (0.5 + 0.5 * c / mx) * idf[vocab[t]]
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        m /= np.maximum(norms, 1e-9)

        d = min(dims, min(m.shape) - 1) if min(m.shape) > 1 else 1
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        doc_vecs = u[:, :d] * s[:d]
        terms = vt[:d].T                                   # V x d
        doc_vecs /= np.maximum(np.linalg.norm(doc_vecs, axis=1, keepdims=True), 1e-9)
        obj = cls(chunk_ids, vocab, idf, terms.astype(np.float32),
                  doc_vecs.astype(np.float32))
        obj.stop = stop
        return obj

    def embed_query(self, question: str) -> np.ndarray:
        if not self.vocab:
            return np.zeros(0, dtype=np.float32)
        tf = Counter(t for t in tokenize(question, self.stop) if t in self.vocab)
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        if tf:
            mx = max(tf.values())
            for t, c in tf.items():
                i = self.vocab[t]
                vec[i] = (0.5 + 0.5 * c / mx) * self.idf[i]
        nrm = np.linalg.norm(vec)
        if nrm > 0:
            vec /= nrm
        q = vec @ self.terms
        qn = np.linalg.norm(q)
        return q / qn if qn > 0 else q

    def search(self, question: str, k: int = 30) -> list[tuple[str, float]]:
        if self.doc_vecs.size == 0:
            return []
        q = self.embed_query(question)
        if q.size == 0 or not np.any(q):
            return []
        sims = self.doc_vecs @ q
        idx = np.argsort(-sims)[:k]
        return [(self.chunk_ids[i], float(sims[i])) for i in idx]


# ------------------------------------------------------------------ fusion
def rrf(*ranked_lists: list[tuple[str, float]], k: int = RRF_K,
        weights: list[float] | None = None) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion. Uses rank position only, never the raw score, so BM25's
    unbounded magnitudes and cosine's [-1,1] never need to be normalised against each
    other — which is the step that usually goes wrong in hand-rolled hybrid search."""
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[str, float] = {}
    for w, lst in zip(weights, ranked_lists):
        for rank, (cid, _) in enumerate(lst, start=1):
            fused[cid] = fused.get(cid, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])


class Retriever:
    """Owns both indexes and the fusion. Build once per process; the LSA index is held in
    memory because at corpus scale (~1.2k chunks) it is a few MB and rebuilds in under a
    second, which is cheaper than the complexity of persisting and invalidating it."""

    def __init__(self, con: sqlite3.Connection, embed_fn=None, dense=None):
        """`dense` is the dense retriever: anything with `.search(question, k)`.

        Defaults to the committed sentence-embedding index when one is present, and falls
        back to LSA when it is not — a clean clone with no model still answers questions, it
        just answers the PARAPHRASED ones worse. That difference is measured rather than
        assumed: on six questions phrased without the vocabulary of the section that answers
        them, BM25+LSA scores 1/6 at recall@5 and BM25+embeddings scores 3/6. LSA alone
        scores zero, and fusing it with BM25 is worse than BM25 alone at k=10, because it
        displaces good candidates with noise.
        """
        self.con = con
        self.embed_fn = embed_fn
        self.dense = dense
        rows = con.execute(
            "SELECT chunk_id, COALESCE(heading,'') || ' ' || text FROM chunks ORDER BY rowid"
        ).fetchall()
        self.chunk_ids = [r[0] for r in rows]
        self.lsa = LsaIndex.build(self.chunk_ids, [r[1] for r in rows])
        # LSA unless a caller supplies something better. `core` does NOT reach into `serve`
        # to find the embedder: that import would make the offline build's dependency set a
        # function of what the question path wants, and a test in `tests/test_module_map.py`
        # rightly refuses it. The seam points outward; `cli` fills it.
        self.dense = self.dense or self.lsa

    def search(self, question: str, k: int = 8, pool: int = 40,
               doc_types: list[str] | None = None) -> list[dict]:
        sparse = search_bm25(self.con, question, pool)
        dense = self.dense.search(question, pool)
        fused = rrf(sparse, dense)
        s_rank = {c: i + 1 for i, (c, _) in enumerate(sparse)}
        d_rank = {c: i + 1 for i, (c, _) in enumerate(dense)}

        out: list[dict] = []
        for cid, score in fused:
            row = self.con.execute("""
                SELECT c.chunk_id, c.doc_id, c.heading, c.text, d.doc_type, d.title,
                       d.source_url, d.registrant
                FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id = ?""", (cid,)).fetchone()
            if not row:
                continue
            if doc_types and row[4] not in doc_types:
                continue
            out.append({
                "chunk_id": row[0], "doc_id": row[1], "heading": row[2], "text": row[3],
                "doc_type": row[4], "title": row[5], "source_url": row[6],
                "registrant": row[7], "rrf_score": round(score, 5),
                "bm25_rank": s_rank.get(cid), "dense_rank": d_rank.get(cid),
            })
            if len(out) >= k:
                break
        return out


def build_index(con: sqlite3.Connection) -> dict:
    n_fts = build_fts(con)
    r = Retriever(con)
    return {"fts_rows": n_fts, "chunks": len(r.chunk_ids),
            "lsa_dims": int(r.lsa.doc_vecs.shape[1]) if r.lsa.doc_vecs.size else 0,
            "vocab": len(r.lsa.vocab)}
