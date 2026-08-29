"""The whole offline build, in one command.

    python -m data.build

Snapshot -> SQLite -> BM25 index -> entity mentions -> entity graph. Offline and free when
the committed extraction cache covers the corpus, which it does; a chunk the cache has never
seen needs ANTHROPIC_API_KEY and is the only thing that costs anything.

WHY ONE COMMAND. This was three, and two of them existed only as scripts I had run by hand,
so a clean clone could not reproduce the mention table or the graph at all. A build step that
is not a command is a build step that only works on the machine where it was invented.

WHY SO FEW ARTIFACTS. Everything below is derived from two committed inputs — the openFDA
snapshot in data/sources/ and the document text in data/corpus/ — plus the extraction cache,
which is committed for one reason: regenerating it is 884 model calls, and nothing else here
costs money to rebuild. supply_qa.db is not committed because this command reproduces it in
seconds.

    committed        data/sources/*.json.gz   data/corpus/**/*.txt   data/extractions.json
    derived          data/supply_qa.db  (tables, chunks, FTS, mentions, graph)
    runtime only     data/sessions.db   (conversation history)
"""
from __future__ import annotations
import re
import sys
from collections import Counter

MIN_EVIDENCE_CHARS = 24
PREFIX_CHARS = 60


def _norm(s: str) -> str:
    """Whitespace and smart punctuation folded. The model retypes an evidence sentence
    rather than slicing it, so the words agree and the punctuation sometimes does not."""
    s = (s or "").replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"').replace("—", "-")
    return re.sub(r"\s+", " ", s).strip()


def locate(evidence: str, chunks: list[tuple[str, str]]) -> str | None:
    """Which chunk a remembered sentence now lives in.

    Re-chunking moves boundaries, which invalidates a cache keyed on chunk text — the wrong
    price for a change that altered no word of the corpus. Every cached entity carries the
    sentence it was read from, and that sentence still exists somewhere in the re-cut text.
    """
    if len(evidence) < MIN_EVIDENCE_CHARS:
        return None
    for cid, text in chunks:
        if evidence in text:
            return cid
    head = evidence[:PREFIX_CHARS]
    for cid, text in chunks:
        if head in text:
            return cid
    return None


def main() -> int:
    from data import ingest
    ingest.main()

    from data import profile_catalog
    from triage.core import db, graph
    from triage.build import mentions
    from triage.build.extract import Cache, Extraction, Extractor, split_known

    con = db.connect()
    chunks = [(r[0], r[1], r[2]) for r in con.execute(
        "SELECT c.chunk_id, c.text, d.doc_type FROM chunks c "
        "JOIN documents d ON d.doc_id = c.doc_id")]
    cache = Cache().load()

    # 1. Anything the cache already holds for this exact chunk text.
    from triage.build.extract import cache_key
    from triage.core.llm import available, model_name
    model = model_name("extractor")
    have = {cid for cid, text, _dt in chunks if cache.get(cache_key(text, model))}
    missing = [(cid, t, dt) for cid, t, dt in chunks if cid not in have]

    entities: list[tuple[str, object]] = []
    results = {}
    if have:
        hits = {cid: Extraction.model_validate(cache.get(cache_key(t, model)))
                for cid, t, _dt in chunks if cid in have}
        results.update(hits)

    # 2. For chunks the cache does not cover, re-attach entities whose evidence sentence is
    #    still findable. Costs nothing and usually covers a re-chunking entirely.
    normed = [(cid, _norm(t)) for cid, t, _dt in chunks]
    placed: set[str] = set()
    if missing:
        remapped = 0
        for raw in cache.data.values():
            try:
                ex = Extraction.model_validate(raw)
            except Exception:
                continue
            for e in ex.entities:
                hit = locate(_norm(e.evidence), normed)
                if hit and hit not in have:
                    key = (hit, _norm(e.text).lower(), e.type)
                    if key in placed:
                        continue
                    placed.add(key)
                    entities.append((hit, e))
                    remapped += 1
        covered = {cid for cid, _e in entities}
        missing = [c for c in missing if c[0] not in covered]
        print(f"  remapped   {remapped:>6} mentions from the cache "
              f"({len(missing)} chunks still uncovered)")

    # 3. Only now, and only if there is a key, does anything cost money.
    if missing and available():
        from triage.core.llm import Claude
        ex = Extractor(Claude(node="extractor"), cache, concurrency=8)
        results.update(ex.run(missing))
        print(f"  extracted  {ex.stats}")
    elif missing:
        print(f"  {len(missing)} chunks unextracted (no ANTHROPIC_API_KEY); "
              f"document scoping will be partial")

    inside, _outside = split_known(results)
    entities += inside

    linked = [mentions.link(con, cid, e.text, e.type, e.evidence, e.confidence)
              for cid, e in entities]
    counts = mentions.persist(con, linked)

    con.executescript("DROP TABLE IF EXISTS graph_mention; DROP TABLE IF EXISTS graph_entity;")
    g = graph.GraphStore(con)
    for m in linked:
        eid = graph.entity_id(m.type, m.normalised, m.ref_id)
        g.upsert_entity(eid, m.type, m.surface, m.normalised, m.ref_id, m.status)
        g.link(eid, m.chunk_id, m.surface, m.evidence, m.confidence)
    g.commit()
    s = g.stats()
    print(f"  mentions   {counts['total']:>6}   ({counts.get('linked', 0)} linked to a firm, "
          f"{counts.get('pending_sme', 0)} awaiting review)")
    print(f"  graph      {s['entities']:>6} entities, {s['mentions']} mentions, "
          f"{s['chunks_covered']} chunks covered")
    # The catalogue's own index text, profiled from the data that was just loaded. Build time
    # rather than question time: the prompt must not depend on a database scan, and a clean
    # clone has to be able to index the catalogue from committed files alone.
    con.close()
    profile_catalog.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
