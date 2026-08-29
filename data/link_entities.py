"""Offline step: extract entities from the corpus, link them, build the graph.

    python -m data.link_entities

Needs ANTHROPIC_API_KEY. Cached by chunk content hash in `data/extractions.json`, so a
re-run after adding documents costs one call per new chunk, not one per chunk.

This existed only as an ad-hoc script until now, which meant `chunk_entity` and the graph
could not be reproduced from a clean clone — the one part of the build with no command.
"""
from __future__ import annotations
import sys
import time
from collections import Counter

from triage import db, graph
from triage.entities import mentions
from triage.extract import Extractor, split_known
from triage.llm import Claude


def main() -> int:
    con = db.connect()
    chunks = [(r[0], r[1], r[2]) for r in con.execute(
        "SELECT c.chunk_id, c.text, d.doc_type FROM chunks c "
        "JOIN documents d ON d.doc_id = c.doc_id")]
    print(f"{len(chunks):,} chunks", flush=True)

    llm = Claude(node="extractor")
    ex = Extractor(llm, concurrency=8)
    t0 = time.time()
    results = ex.run(chunks)
    print(f"extract  {ex.stats}  {time.time() - t0:.0f}s", flush=True)
    ex.record_proposals(results)

    inside, outside = split_known(results)
    print(f"entities {len(inside):,} known type, {len(outside):,} proposed", flush=True)
    print("by type ", Counter(e.type for _c, e in inside).most_common(), flush=True)

    linked = [mentions.link(con, cid, e.text, e.type, e.evidence, e.confidence)
              for cid, e in inside]
    print(f"link     {mentions.persist(con, linked)}", flush=True)

    # The graph is derived from the mentions, not a second source of truth.
    con.executescript("DROP TABLE IF EXISTS graph_mention; DROP TABLE IF EXISTS graph_entity;")
    g = graph.GraphStore(con)
    for m in linked:
        eid = graph.entity_id(m.type, m.normalised, m.firm_id)
        g.upsert_entity(eid, m.type, m.surface, m.normalised, m.firm_id, m.status)
        g.link(eid, m.chunk_id, m.surface, m.evidence, m.confidence)
    g.commit()
    print(f"graph    {g.stats()}", flush=True)
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
