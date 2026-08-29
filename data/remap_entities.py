"""Re-attach already-extracted entities to re-cut chunks, without calling the model again.

Chunk boundaries move whenever parsing improves, and the extraction cache is keyed on chunk
TEXT — so every boundary change invalidates all of it and costs a full re-extraction. That is
the wrong price for a change that did not alter a single word of the corpus.

It does not have to be paid. Every extracted entity carries the SENTENCE it came from, and
that sentence still exists somewhere in the re-cut text. Finding which new chunk contains it
re-attributes the entity exactly, using no model at all:

    cached extraction (old chunk)          new chunk
      "Baxter Healthcare" ORG      ─┐
      evidence: "PRAECIS and BAXTER  ├──▶  the chunk whose text contains that sentence
                 desire to have…"   ─┘

Whitespace is normalised on both sides because re-chunking rejoins blocks differently — the
words are identical, the line breaks are not.
"""
from __future__ import annotations
import re
import sys
from collections import Counter

from triage import db, graph
from triage.entities import mentions
from triage.extract import Cache, Extraction

MIN_EVIDENCE_CHARS = 24        # shorter than this matches too many passages to be evidence
PREFIX_CHARS = 60              # a distinctive opening, when the full sentence does not match


def _norm(s: str) -> str:
    """Whitespace and quote characters folded. Re-chunking rejoins blocks differently, and
    the model retypes an evidence sentence rather than slicing it — so the words agree and
    the punctuation sometimes does not."""
    s = (s or "").replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip()


def locate(evidence: str, chunks: list[tuple[str, str]]) -> tuple[str | None, str]:
    """Which chunk this sentence came from, and how confidently it was placed.

    Exact containment first. Failing that, a distinctive prefix: the model occasionally
    trims or reflows the tail of a sentence it quotes, and the opening is what identifies it.
    """
    if evidence:
        for cid, text in chunks:
            if evidence in text:
                return cid, "exact"
        head = evidence[:PREFIX_CHARS]
        if len(head) >= MIN_EVIDENCE_CHARS:
            for cid, text in chunks:
                if head in text:
                    return cid, "prefix"
    return None, "unplaced"


def main() -> int:
    con = db.connect()
    chunks = [(r[0], _norm(r[1])) for r in con.execute("SELECT chunk_id, text FROM chunks")]
    cache = Cache().load()
    print(f"{len(cache.data):,} cached extractions, {len(chunks):,} chunks", flush=True)

    seen: set[tuple[str, str, str]] = set()
    linked, how = [], Counter()
    for raw in cache.data.values():
        try:
            ex = Extraction.model_validate(raw)
        except Exception:
            continue
        for e in ex.entities:
            ev = _norm(e.evidence)
            hit, tier = locate(ev if len(ev) >= MIN_EVIDENCE_CHARS else "", chunks)
            how[tier] += 1
            if hit is None:
                continue
            key = (hit, _norm(e.text).lower(), e.type)
            if key in seen:
                continue
            seen.add(key)
            linked.append(mentions.link(con, hit, e.text, e.type, e.evidence, e.confidence))

    print(f"placed {len(linked):,} mentions   {dict(how)}", flush=True)
    print(f"types  {Counter(m.type for m in linked).most_common()}", flush=True)
    print(f"link   {mentions.persist(con, linked)}", flush=True)

    con.executescript("DROP TABLE IF EXISTS graph_mention; DROP TABLE IF EXISTS graph_entity;")
    g = graph.GraphStore(con)
    for m in linked:
        eid = graph.entity_id(m.type, m.normalised, m.firm_id)
        g.upsert_entity(eid, m.type, m.surface, m.normalised, m.firm_id, m.status)
        g.link(eid, m.chunk_id, m.surface, m.evidence, m.confidence)
    g.commit()
    print(f"graph  {g.stats()}", flush=True)
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
