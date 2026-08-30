"""The document executor — hybrid retrieval, scoped by whatever ran before it.

Thin on purpose. The retrieval itself (BM25 + LSA, fused by RRF) already exists and is
deterministic; what this adds is the one thing a DAG node needs that a bare search does not:
the ability to be scoped by an upstream node's RESULT.

That is the whole point of the dependency edge. "Which firms have the most shortages and
what do their contracts say about termination" is two nodes, and the second one is
meaningless until the first has named the firms. Run it unscoped and it returns termination
clauses from the whole corpus — a confident, well-cited answer about the wrong companies.
`registrants` is how the executor passes those names down.
"""
from __future__ import annotations
import re


def _tokens(s: str) -> set[str]:
    """Loose match keys. Registrants are written as EDGAR filed them ("Pfizer Inc.") and
    firm names as FDA published them ("Pfizer Inc"), so exact equality finds nothing."""
    return {t for t in re.split(r"[^a-z0-9]+", (s or "").lower()) if len(t) > 2}


_LEGAL = {"inc", "llc", "ltd", "corp", "corporation", "company", "plc", "gmbh", "sa",
          "co", "holdings", "group", "pharmaceuticals", "pharmaceutical", "pharma",
          "laboratories", "labs", "usa", "limited"}


def _identifying(s: str) -> set[str]:
    """Drop the boilerplate every drug company shares, or "Pharmaceuticals" alone would
    match every registrant in the corpus."""
    return _tokens(s) - _LEGAL


class DocsAgent:
    """`retriever` is a built `retrieval.Retriever`. It is shared and its connection is not
    thread-safe, so the executor holds a lock around `search`; building one per thread would
    rebuild the LSA index each time."""

    def __init__(self, retriever, k: int = 8, con=None, rerank: bool = True):
        self.retriever = retriever
        self.k = k
        # A cross-encoder over a 6k shortlist. ON, and k is 8, and those two numbers were
        # chosen together: 4/6 on the paraphrase eval against 3/6 for BM25 alone and 2/6 for
        # fusion alone. Neither half beats BM25 by itself — fusion widens the candidate net
        # and reranking picks from it. At k=5 or 6 the pairing collapses back to 2/6, so
        # lowering k without re-measuring buys the cost and none of the benefit.
        self.rerank = rerank
        # When a connection is given, scoping uses EXTRACTED MENTIONS rather than the
        # document's filer. That is the difference between reaching Baxter's 91 passages and
        # reaching none of them: Baxter filed no document, so filer-scoping could never see
        # it — and failed silently, returning other companies' clauses.
        self.con = con

    def _authored_chunks(self, firm_ids: list[str]) -> set[str]:
        """Chunks from documents these firms FILED. Empty when they filed none, which is the
        common case: six registrants filed this corpus and the questions name far more
        companies than that."""
        q = ",".join("?" * len(firm_ids))
        return {r[0] for r in self.con.execute(
            f"SELECT ch.chunk_id FROM chunks ch JOIN documents d ON d.doc_id = ch.doc_id "
            f"WHERE d.firm_id IN ({q})", firm_ids)}

    def run(self, question: str, registrants: list[str] | None = None,
            firm_ids: list[str] | None = None, k: int | None = None) -> dict:
        k = k or self.k

        # Mention-level scoping first, when the upstream node resolved actual ids.
        if firm_ids and self.con is not None:
            # The graph, not the flat mention table: identity is merged there, so the many
            # spellings of one company are one node and a firm id reaches every passage that
            # named it under any surface form.
            from ..core.graph import GraphStore
            allowed = GraphStore(self.con).chunks_for(firm_ids)
            scoped_by = "mentions"

            # AUTHORSHIP BEATS MENTION when the firm filed something itself.
            #
            # Mention-scoping answers "passages ABOUT this firm", which is the only thing
            # available for a company that filed nothing — Baxter appears in 65 contract
            # passages and filed none of them. But asked what PFIZER's risk disclosures say,
            # it returned two passages from Teva's and Viatris's own 10-Ks, because both name
            # "Pfizer Injectables" as a competitor. The answer then attributed Teva's words
            # to Pfizer, in prose, with a citation. That is the wrong-company failure this
            # system exists to prevent, arrived at through the scope meant to prevent it.
            #
            # So: if these firms authored documents, their own words are what "their
            # disclosures" means, and mentions are the fallback rather than the default.
            own = self._authored_chunks(firm_ids)
            if own:
                allowed = own
                scoped_by = "authorship"
            trace = {"query": question, "scoped_by": scoped_by, "firm_ids": list(firm_ids),
                     "eligible_chunks": len(allowed)}
            if not allowed:
                # No passage names these firms. An unscoped fallback would answer about
                # other companies without saying so.
                trace.update({"hits": 0, "chunk_ids": [], "scope_matched": False})
                return {"kind": "docs", "citations": [], "trace": trace}
            hits = [h for h in self.retriever.search(question, k=k * 8)
                    if h["chunk_id"] in allowed][:k]
            trace.update({"hits": len(hits), "scope_matched": bool(hits),
                          "chunk_ids": [h["chunk_id"] for h in hits]})
            return {"kind": "docs", "citations": hits, "trace": trace}

        asked_to_scope = bool(registrants)
        scope = [r for r in (registrants or []) if _identifying(r)]
        trace: dict = {"query": question, "scoped_to": scope}

        if asked_to_scope and not scope:
            # An upstream node handed down firms, but every one of them reduced to legal
            # boilerplate. Dropping the scope here would silently turn a scoped search into
            # a corpus-wide one — the exact wrong-companies failure the edge exists to
            # prevent, arrived at by a different route. An empty result is the honest answer.
            trace.update({"hits": 0, "chunk_ids": [], "scope_matched": False,
                          "scope_unusable": list(registrants)})
            return {"kind": "docs", "citations": [], "trace": trace}

        # Name the firms in the query text too. Scoping alone only filters what BM25 and the
        # dense side already surfaced; naming them changes what gets surfaced at all.
        query = f"{question} {' '.join(scope)}".strip() if scope else question
        # Over-fetch when scoping, because the filter below discards from the top — and when
        # reranking, because a precision stage handed only k candidates can reorder them but
        # can never reach the one that sat at k+1.
        pool = k * 6 if (scope or self.rerank) else k
        hits = self.retriever.search(query, k=pool)

        if scope:
            wanted = set()
            for r in scope:
                wanted |= _identifying(r)
            kept = [h for h in hits if _identifying(h.get("registrant") or "") & wanted]
            trace["hits_before_scope"] = len(hits)
            # A scope that matches nothing means the upstream firms have no documents in the
            # corpus. Returning the unscoped hits would answer about other companies without
            # saying so, which is the exact failure the edge exists to prevent.
            hits = kept[:pool] if self.rerank else kept[:k]
            trace["scope_matched"] = bool(kept)

        if self.rerank:
            from . import reranker
            before = [h["chunk_id"] for h in hits[:k]]
            hits = reranker.rerank(question, hits, k)
            trace["reranked"] = True
            trace["rerank_changed_top_k"] = before != [h["chunk_id"] for h in hits]
        else:
            hits = hits[:k]

        trace["hits"] = len(hits)
        trace["chunk_ids"] = [h["chunk_id"] for h in hits]
        return {"kind": "docs", "citations": hits, "trace": trace}
