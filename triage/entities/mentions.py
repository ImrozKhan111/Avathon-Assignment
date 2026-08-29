"""Mentions — extracted entities, normalised, linked to a row, and stored.

The gap this closes. `documents.firm_id` records who FILED a document, and that was the only
bridge from the unstructured side to the structured one. So a firm could be all over the
corpus and remain unreachable:

    Baxter      appears in 93 chunks   |   documents filed by it: 0

`DocsAgent` scoped on the filer, so a question about Baxter's supply terms could never reach
those 93 passages — and it did not fail visibly, it returned other companies' clauses,
fluently and with citations.

THREE STEPS, EACH SOMEONE ELSE'S JOB

    extract    triage/extract.py      spans + types, from the model, cached by content hash
    normalise  here                   surface form -> a comparable key
    link       entities/linker.py     that key -> a row id, or a question for a person

The split matters because the first attempt collapsed them. Dictionary lookup searched 1,440
known firm names through the text, which conflated "is this an entity" with "which entity is
it" — and having no type at all, had to decide from capitalisation ratios whether "China" was
a company. It is not; it is a GEO, and a type label settles in one field what string
statistics could not settle.

WHAT IS STORED, AND WHY UNLINKED MENTIONS ARE KEPT

Seragen, Hollister-Stier, McKesson and Cardinal Health are real companies with no row in
`firms` — 14 of 20 documents are filed by one. They will be typed ORG correctly and fail to
link, every time. That is not a bug; it is the honest signal that `firms` is a registrant
table rather than a company table. Storing them makes it visible instead of leaving someone
to conclude the matcher is broken.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

from . import linker

_WS = re.compile(r"\s+")
_LEGAL = re.compile(r"\b(inc|llc|ltd|corp|corporation|company|co|plc|gmbh|limited|"
                    r"incorporated|lp|llp|sa|nv|ag)\b\.?", re.I)


def normalise(surface: str) -> str:
    """A comparable key for a surface form.

    Deliberately mild: case folded, punctuation and legal suffixes dropped, whitespace
    collapsed. It is NOT trying to resolve anything — "Hospira" and "Hospira, Inc." become
    the same key, while "Hospira" and "Hospira Lake Forest" stay different, because deciding
    whether those are the same company is the linker's job and it has evidence this step
    does not.
    """
    s = _LEGAL.sub(" ", (surface or "").lower())
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return _WS.sub(" ", s).strip()


@dataclass
class LinkedMention:
    chunk_id: str
    surface: str          # exactly as the document wrote it
    normalised: str
    type: str
    evidence: str
    confidence: str       # the extractor's, about the SPAN
    # The structured thing this mention was grounded to, when one was found. Generic
    # because the targets are: a firm id for ORG, and the canonical VALUE for the rest --
    # a drug name is its own identifier, there being no drug table to hold a surrogate key.
    ref_id: str | None = None
    score: float = 0.0              # the linker's, about the MATCH
    status: str = "unlinked"        # 'linked' | 'unlinked' | 'pending_sme'
    reason: str = ""


SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_entity (
  chunk_id   TEXT NOT NULL,
  surface    TEXT NOT NULL,   -- verbatim, as the document wrote it
  normalised TEXT NOT NULL,   -- the comparable key
  type       TEXT NOT NULL,   -- an ontology entity type
  evidence   TEXT,            -- the sentence it came from; the only way to check a link
  confidence TEXT,            -- the extractor's confidence in the SPAN
  ref_id     TEXT,            -- a firm id, or a canonical value like drug:colchicine
  score      REAL,            -- the linker's confidence in the MATCH
  status     TEXT NOT NULL,   -- 'linked' | 'unlinked' | 'pending_sme'
  reason     TEXT,
  PRIMARY KEY (chunk_id, normalised, type),
  FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id));
CREATE INDEX IF NOT EXISTS idx_chunk_entity_ref ON chunk_entity(ref_id);
CREATE INDEX IF NOT EXISTS idx_chunk_entity_status ON chunk_entity(status);
CREATE INDEX IF NOT EXISTS idx_chunk_entity_type ON chunk_entity(type);
"""

# Only these types have an id to link to. The rest are extracted and stored unlinked, which
# is a real outcome — see `triage/concepts.py` for how that is derived rather than declared.
# What each non-ORG type is grounded to, as (table, column) pairs. ORG is absent because it
# has a real resolver — many spellings collapse onto one firm and that needs evidence. These
# do not: a drug name either matches a value in the data or it does not, so the whole of
# their linking is "is this string one of the values, unambiguously".
GROUNDING: dict[str, list[tuple[str, str]]] = {
    "DRUG":    [("shortages", "norm_drug"), ("products", "norm_drug"),
                ("products", "generic_name")],
    "PRODUCT": [("products", "brand_name")],
    "GEO":     [("recalls", "country"), ("recalls", "state")],
}
LINKABLE = {"ORG", *GROUNDING}

_VALUE_INDEX: dict[str, dict[str, dict[str, str]]] | None = None


def value_index(con, rebuild: bool = False) -> dict[str, dict[str, dict[str, str]]]:
    """{type: {normalised value: {canonical values}}} for every non-ORG groundable type.

    A set, not a value, because UNIQUENESS is the whole test. Normalisation collapses
    "LIDODERM ®" and "Lidoderm" onto one key, which is the point — but it can also collapse
    two genuinely different things, and a mention matching both is exactly the case that must
    not be guessed. Ambiguity here is answerable by a person and unanswerable by a string
    comparison, so it becomes a question rather than a link.
    """
    global _VALUE_INDEX
    if _VALUE_INDEX is not None and not rebuild:
        return _VALUE_INDEX
    idx: dict[str, dict[str, dict[str, str]]] = {}
    for etype, sources in GROUNDING.items():
        bucket: dict[str, dict[str, str]] = {}
        for table, column in sources:
            try:
                rows = con.execute(
                    f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL")
            except Exception:
                continue                       # a column the schema does not have
            for (raw,) in rows:
                key = normalise(str(raw))
                if not key:
                    continue
                # Keyed by casefold, valued by the first raw spelling seen. Without the fold,
                # `norm_drug` holding both "Testosterone" and "testosterone" counted as two
                # candidates and the mention was queued for a person to choose between a
                # string and itself. Ambiguity has to mean two different THINGS.
                bucket.setdefault(key, {}).setdefault(str(raw).casefold(), str(raw))
        idx[etype] = bucket
    _VALUE_INDEX = idx
    return idx


def link(con, chunk_id: str, surface: str, etype: str,
         evidence: str = "", confidence: str = "low") -> LinkedMention:
    """One extracted span -> a mention row. The linker decides; this only routes."""
    m = LinkedMention(chunk_id=chunk_id, surface=surface, normalised=normalise(surface),
                      type=etype, evidence=evidence, confidence=confidence)
    if etype not in LINKABLE:
        m.reason = f"{etype} has no identifier in this schema"
        return m

    if etype in GROUNDING:
        # No resolver, because there is nothing to resolve: a drug name is either one of the
        # values in the data or it is not. The only judgement is uniqueness.
        hits = value_index(con).get(etype, {}).get(m.normalised, {})
        if not hits:
            m.reason = f"no {etype.lower()} in the data matches this name"
        elif len(hits) > 1:
            m.status = "pending_sme"
            m.reason = f"ambiguous: matches {sorted(hits.values())[:3]}"
        else:
            m.ref_id = f"{etype.lower()}:{next(iter(hits.values()))}"
            m.status, m.score, m.reason = "linked", 1.0, "exact value match"
        return m

    # Exact evidence only — see `linker.resolve_one`. Documents write names in
    # full, so a prefix or edit-distance match here is a coincidence, not an
    # abbreviation.
    resolved = linker.resolve_one(con, surface, stages=linker.EXACT_ONLY)
    best = resolved.best
    if best is None:
        m.reason = "no candidate firm shares an identifying token"
        return m
    m.score = round(best.score, 3)
    if resolved.status == "resolved":
        m.ref_id, m.status, m.reason = best.firm_id, "linked", "resolved by the linker"
    else:
        # Ambiguous, or too weak to trust. Never guessed — a wrong link attributes a clause
        # to the wrong company and reads perfectly well while doing it.
        m.status = "pending_sme"
        m.reason = f"{resolved.status}: best {best.firm_id} at {m.score}"
    return m


def persist(con, mentions: list[LinkedMention]) -> dict:
    # `CREATE TABLE IF NOT EXISTS` is silent about a table that exists with the WRONG shape,
    # which is how a schema change turns into `no such column` half an hour into a build. The
    # column that moved is `firm_id` -> `ref_id`, because the reference stopped being a firm.
    # Dropping is safe here and only here: the build re-links every mention from the cache on
    # every run, so this table is derived rather than accumulated.
    cols = {r[1] for r in con.execute("PRAGMA table_info(chunk_entity)")}
    if cols and "ref_id" not in cols:
        con.execute("DROP TABLE chunk_entity")
    con.executescript(SCHEMA)
    con.executemany(
        "INSERT OR REPLACE INTO chunk_entity(chunk_id, surface, normalised, type, evidence, "
        "confidence, ref_id, score, status, reason) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(m.chunk_id, m.surface, m.normalised, m.type, m.evidence[:400], m.confidence,
          m.ref_id, m.score, m.status, m.reason[:200]) for m in mentions])
    con.commit()
    counts: dict[str, int] = {"total": len(mentions)}
    for m in mentions:
        counts[m.status] = counts.get(m.status, 0) + 1
    return counts


def chunks_mentioning(con, firm_ids: list[str]) -> set[str]:
    """Chunks NAMING any of these firms — mention-level scoping for the document executor,
    replacing "who filed the document".

    Linked mentions only. One awaiting a person is not evidence yet, and using it anyway
    would defeat the point of having queued it.
    """
    if not firm_ids:
        return set()
    q = ",".join("?" * len(firm_ids))
    return {r[0] for r in con.execute(
        f"SELECT DISTINCT chunk_id FROM chunk_entity "
        f"WHERE ref_id IN ({q}) AND status = 'linked'", firm_ids)}


def review_queue(con, limit: int = 50) -> list[dict]:
    """What a subject-matter expert is asked to look at — grouped by normalised surface, so
    one decision covers every chunk that used it."""
    return [dict(r) for r in con.execute(
        "SELECT normalised, type, max(surface) AS surface, count(*) AS n_chunks, "
        "       max(ref_id) AS best_ref, max(score) AS best_score, max(reason) AS reason "
        "FROM chunk_entity WHERE status = 'pending_sme' "
        "GROUP BY normalised, type ORDER BY n_chunks DESC LIMIT ?", (limit,))]


def unlinked_entities(con, limit: int = 50) -> list[dict]:
    """Typed but with nothing to link to. A large population here means the entity universe
    is incomplete — not that the matcher is broken."""
    return [dict(r) for r in con.execute(
        "SELECT type, normalised, max(surface) AS surface, count(*) AS n_chunks "
        "FROM chunk_entity WHERE status = 'unlinked' "
        "GROUP BY type, normalised ORDER BY n_chunks DESC LIMIT ?", (limit,))]


def record_sme_decision(con, normalised: str, etype: str, firm_id: str | None,
                        reason: str = "") -> int:
    """A person's verdict, applied to every chunk that used the surface."""
    cur = con.execute(
        "UPDATE chunk_entity SET ref_id = ?, status = ?, reason = ? "
        "WHERE normalised = ? AND type = ?",
        (firm_id, "linked" if firm_id else "unlinked",
         reason or "reviewed by an expert", normalised, etype))
    con.commit()
    return cur.rowcount
