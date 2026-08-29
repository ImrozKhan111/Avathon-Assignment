"""The entity graph — which companies are named where, with provenance.

Bipartite by design: entity nodes and chunk nodes, joined by MENTIONED_IN. There are no
entity-to-entity edges, because a relation between two companies is a separate claim needing
its own extraction and its own corroboration, and nothing here queries one. What the system
needs is "which passages are about this firm", which is exactly one hop.

    (ORG Baxter Healthcare) ──MENTIONED_IN──▶ (chunk CONTRACT-…#003)
       grounded FIRM-baxter-healthcare          evidence: "PRAECIS and BAXTER desire…"

WHY IT IS A GRAPH AND NOT A LOOKUP TABLE. Both directions are queries the app makes. From a
firm the SQL side ranked, find its passages — that is how a document node gets scoped. From
a retrieved passage, find every company it names — that is how an answer can say who a clause
is actually about, rather than naming whoever filed the document.

WHY SQLITE. Nodes and edges are in the thousands, and everything else here is already
SQLite, so the graph joins to the tables it grounds to in one connection. `GraphStore` is a
small interface (`upsert_entity`, `link`, `chunks_for`, `entities_in`, `stats`); a property-
graph backend would implement the same surface without touching a caller.
"""
from __future__ import annotations
import re

SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_entity (
  entity_id   TEXT PRIMARY KEY,   -- 'org:FIRM-baxter-healthcare' | 'org:hollister-stier'
  type        TEXT NOT NULL,      -- an ontology entity type
  label       TEXT NOT NULL,      -- the fullest surface form seen
  normalised  TEXT NOT NULL,      -- the comparable key
  grounded_id TEXT,               -- the structured row, when one exists
  status      TEXT NOT NULL,      -- 'linked' | 'pending_sme' | 'unlinked'
  n_chunks    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_graph_entity_grounded ON graph_entity(grounded_id);
CREATE INDEX IF NOT EXISTS idx_graph_entity_status ON graph_entity(status);

CREATE TABLE IF NOT EXISTS graph_mention (
  entity_id  TEXT NOT NULL,
  chunk_id   TEXT NOT NULL,
  surface    TEXT NOT NULL,       -- verbatim, as this passage wrote it
  evidence   TEXT,                -- the sentence; the only way anyone checks a link
  confidence TEXT,
  PRIMARY KEY (entity_id, chunk_id),
  FOREIGN KEY (entity_id) REFERENCES graph_entity(entity_id),
  FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id));
CREATE INDEX IF NOT EXISTS idx_graph_mention_chunk ON graph_mention(chunk_id);
"""

_SLUG = re.compile(r"[^a-z0-9]+")


def entity_id(etype: str, normalised: str, grounded_id: str | None = None) -> str:
    """Identity is the grounded id where one exists, the normalised name where none does.

    That is what makes re-ingestion idempotent: "Hospira" and "HOSPIRA INC" both ground to
    FIRM-hospira-inc and become one node, and an unlinkable company still merges across the
    chunks that name it instead of becoming one node per passage.
    """
    key = grounded_id or _SLUG.sub("-", (normalised or "").lower()).strip("-")[:60]
    return f"{etype.lower()}:{key}"


class GraphStore:
    def __init__(self, con):
        self.con = con
        con.executescript(SCHEMA)

    # ---- writing ------------------------------------------------------------
    def upsert_entity(self, eid: str, etype: str, label: str, normalised: str,
                      grounded_id: str | None, status: str) -> None:
        self.con.execute(
            "INSERT INTO graph_entity(entity_id, type, label, normalised, grounded_id, "
            "status, n_chunks) VALUES (?,?,?,?,?,?,0) "
            "ON CONFLICT(entity_id) DO UPDATE SET "
            # Keep the fullest surface seen: "Baxter Healthcare Corporation" is more useful
            # in an answer than "BAXTER", and which chunk came first should not decide it.
            "  label = CASE WHEN length(excluded.label) > length(label) "
            "               THEN excluded.label ELSE label END, "
            "  grounded_id = COALESCE(graph_entity.grounded_id, excluded.grounded_id), "
            "  status = CASE WHEN excluded.status = 'linked' THEN 'linked' ELSE status END",
            (eid, etype, label, normalised, grounded_id, status))

    def link(self, eid: str, chunk_id: str, surface: str,
             evidence: str = "", confidence: str = "low") -> None:
        new = self.con.execute(
            "INSERT OR IGNORE INTO graph_mention(entity_id, chunk_id, surface, evidence, "
            "confidence) VALUES (?,?,?,?,?)",
            (eid, chunk_id, surface, (evidence or "")[:400], confidence)).rowcount
        if new:
            self.con.execute(
                "UPDATE graph_entity SET n_chunks = n_chunks + 1 WHERE entity_id = ?", (eid,))

    def commit(self) -> None:
        self.con.commit()

    # ---- reading ------------------------------------------------------------
    def chunks_for(self, grounded_ids: list[str]) -> set[str]:
        """Firm ids -> the passages that NAME them. Scopes a document search by who a
        passage is about rather than by who filed it. Linked entities only: one waiting on a
        person is not evidence yet."""
        if not grounded_ids:
            return set()
        q = ",".join("?" * len(grounded_ids))
        return {r[0] for r in self.con.execute(
            f"SELECT m.chunk_id FROM graph_mention m JOIN graph_entity e "
            f"ON e.entity_id = m.entity_id "
            f"WHERE e.grounded_id IN ({q}) AND e.status = 'linked'", grounded_ids)}

    def entities_in(self, chunk_ids: list[str]) -> list[dict]:
        """The other direction: which companies a retrieved passage names. Lets an answer say
        who a clause is about instead of naming whoever filed the document."""
        if not chunk_ids:
            return []
        q = ",".join("?" * len(chunk_ids))
        return [dict(r) for r in self.con.execute(
            f"SELECT m.chunk_id, e.label, e.type, e.grounded_id, e.status, m.surface "
            f"FROM graph_mention m JOIN graph_entity e ON e.entity_id = m.entity_id "
            f"WHERE m.chunk_id IN ({q}) ORDER BY e.status, e.label", chunk_ids)]

    def evidence_for(self, grounded_id: str, limit: int = 10) -> list[dict]:
        return [dict(r) for r in self.con.execute(
            "SELECT m.chunk_id, m.surface, m.evidence, c.section_path "
            "FROM graph_mention m JOIN graph_entity e ON e.entity_id = m.entity_id "
            "LEFT JOIN chunks c ON c.chunk_id = m.chunk_id "
            "WHERE e.grounded_id = ? LIMIT ?", (grounded_id, limit))]

    def stats(self) -> dict:
        q = lambda s: self.con.execute(s).fetchone()[0]
        return {"entities": q("SELECT count(*) FROM graph_entity"),
                "linked": q("SELECT count(*) FROM graph_entity WHERE status='linked'"),
                "mentions": q("SELECT count(*) FROM graph_mention"),
                "chunks_covered": q("SELECT count(DISTINCT chunk_id) FROM graph_mention"),
                "by_type": {r[0]: r[1] for r in self.con.execute(
                    "SELECT type, count(*) FROM graph_entity GROUP BY type ORDER BY 2 DESC")}}
