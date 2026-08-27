"""Ingest-time entity resolution, type-dispatched.

Two linking problems live here and only one is precomputable:
  * Document-side resolution is BATCH — which supplier is this contract about — done once at
    ingest and materialised into `entity_alias` (authoritative forms) + `entity_mention`
    (every occurrence, with offsets, so a citation can point at the exact span).
  * Query-side mention resolution stays RUNTIME, because you can't precompute what a user types
    — but it becomes a LOOKUP against the index you already built, not a fuzzy search over the
    master, and every runtime resolution writes back (the cache learns).

`resolve()` dispatches on morphology (§04): regex for ids (never fuzzy), vocab for countries,
normalise-then-fuzzy for organisations. Confidence is calibrated per strategy, and the score
decides between RESOLVE, ASK (two candidates within 0.05 → the clarification gate), and REFUSE.
"""
from __future__ import annotations
import re
import sqlite3
import datetime as dt
from difflib import SequenceMatcher

from . import normalize as N

_ALIAS_DDL = """
CREATE TABLE IF NOT EXISTS entity_alias (
  alias_norm TEXT, entity_type TEXT, entity_id TEXT, surface TEXT,
  source TEXT, confidence REAL, first_seen TEXT);
CREATE INDEX IF NOT EXISTS idx_alias_norm ON entity_alias(alias_norm);
CREATE TABLE IF NOT EXISTS entity_mention (
  doc_id TEXT, chunk_id TEXT, entity_type TEXT, entity_id TEXT,
  surface_form TEXT, char_start INT, char_end INT);
CREATE INDEX IF NOT EXISTS idx_mention_entity ON entity_mention(entity_id);
CREATE INDEX IF NOT EXISTS idx_mention_chunk ON entity_mention(chunk_id);
"""


def _today() -> str:
    return "2026-08-27"          # fixed for reproducibility (no wall-clock in the seed path)


def _add_alias(con, alias_norm, etype, eid, surface, source, conf):
    con.execute(
        "INSERT INTO entity_alias(alias_norm,entity_type,entity_id,surface,source,confidence,first_seen)"
        " VALUES (?,?,?,?,?,?,?)",
        (alias_norm, etype, eid, surface, source, conf, _today()))


def build_index(con: sqlite3.Connection, corpus_dir: str | None = None) -> dict:
    """Seed the alias table from the structured masters, then extract mentions from the corpus.
    Idempotent: drops and rebuilds the two entity tables."""
    con.executescript("DROP TABLE IF EXISTS entity_alias; DROP TABLE IF EXISTS entity_mention;")
    con.executescript(_ALIAS_DDL)

    # --- seed authoritative forms from masters -------------------------------------------
    for r in con.execute("SELECT supplier_id, name, short_name FROM suppliers"):
        _add_alias(con, r["supplier_id"].lower(), "supplier", r["supplier_id"], r["supplier_id"], "master", 1.0)
        _add_alias(con, N.normalize_org(r["short_name"]), "supplier", r["supplier_id"], r["short_name"], "master", 1.0)
        _add_alias(con, N.normalize_org(r["name"]), "supplier", r["supplier_id"], r["name"], "master", 1.0)
    for r in con.execute("SELECT material_id, name FROM materials"):
        _add_alias(con, r["material_id"].lower(), "material", r["material_id"], r["material_id"], "master", 1.0)
        _add_alias(con, N.normalize_org(r["name"]), "material", r["material_id"], r["name"], "master", 1.0)
    for r in con.execute("SELECT site_id, name FROM sites"):
        _add_alias(con, r["site_id"].lower(), "site", r["site_id"], r["site_id"], "master", 1.0)
        _add_alias(con, N.normalize_org(r["name"]), "site", r["site_id"], r["name"], "master", 1.0)
    con.commit()

    # --- extract mentions from the corpus ------------------------------------------------
    n_mentions = 0
    if corpus_dir:
        import os
        import json
        manifest = {}
        mpath = os.path.join(corpus_dir, "manifest.json")
        if os.path.exists(mpath):
            manifest = json.load(open(mpath))
        # surface -> (etype, eid) for supplier short_names and material names/ids (tier-1 scan)
        surfaces = []
        for r in con.execute("SELECT supplier_id, short_name FROM suppliers"):
            surfaces.append((r["short_name"], "supplier", r["supplier_id"]))
        for r in con.execute("SELECT material_id, name FROM materials"):
            surfaces.append((r["material_id"], "material", r["material_id"]))
        for fn in sorted(os.listdir(corpus_dir)):
            if not fn.endswith(".txt"):
                continue
            doc_id = fn[:-4]
            text = open(os.path.join(corpus_dir, fn)).read()
            # structured ids by regex (tier-1, exact, never fuzzy)
            for m in N._ANY_ID.finditer(text):
                et = N.id_type(m.group(0)) or "unknown"
                et = {"po": "po", "supplier": "supplier", "material": "material", "site": "site"}.get(et, et)
                con.execute("INSERT INTO entity_mention VALUES (?,?,?,?,?,?,?)",
                            (doc_id, doc_id, et, m.group(0), m.group(0), m.start(), m.end()))
                n_mentions += 1
            # known surface forms (org names / material names) by word-boundary scan
            for surf, et, eid in surfaces:
                for m in re.finditer(r"\b" + re.escape(surf) + r"\b", text):
                    con.execute("INSERT INTO entity_mention VALUES (?,?,?,?,?,?,?)",
                                (doc_id, doc_id, et, eid, surf, m.start(), m.end()))
                    n_mentions += 1
        con.commit()

    n_alias = con.execute("SELECT COUNT(*) FROM entity_alias").fetchone()[0]
    return {"aliases": n_alias, "mentions": n_mentions}


def resolve(surface: str, con: sqlite3.Connection, learn: bool = True) -> dict:
    """Type-dispatched resolution. Returns {decision, entity_id, entity_type, confidence,
    method, candidates}. decision ∈ {resolve, ask, refuse}."""
    surface = surface.strip()

    # Class 1 — structured id: exact against the table, NEVER fuzzy (a near-miss is a different entity)
    if N.looks_like_id(surface):
        et = N.id_type(surface)
        row = con.execute(
            "SELECT entity_id, entity_type FROM entity_alias WHERE alias_norm=? AND source='master' LIMIT 1",
            (surface.lower(),)).fetchone()
        if row:
            return _hit(row, 1.0, "id_exact")
        return {"decision": "refuse", "entity_id": None, "entity_type": et,
                "confidence": 0.0, "method": "id_no_match",
                "reason": f"{surface} matches an id pattern but no such {et} exists", "candidates": []}

    # Class 2 — controlled vocabulary (country): closed set, exact
    if surface.lower() in N.COUNTRY_VOCAB:
        return {"decision": "resolve", "entity_id": N.COUNTRY_VOCAB[surface.lower()],
                "entity_type": "country", "confidence": 1.0, "method": "vocab", "candidates": []}

    # Class 3 — organisation: normalise, exact, else fuzzy (threshold scaled by length)
    norm = N.normalize_org(surface)
    exact = con.execute(
        "SELECT entity_id, entity_type FROM entity_alias WHERE alias_norm=? AND entity_type='supplier' LIMIT 1",
        (norm,)).fetchone()
    if exact:
        return _hit(exact, 0.98, "org_exact")

    scored = []
    for r in con.execute("SELECT DISTINCT alias_norm, entity_id FROM entity_alias WHERE entity_type='supplier'"):
        scored.append((SequenceMatcher(None, norm, r["alias_norm"]).ratio(), r["entity_id"], r["alias_norm"]))
    scored.sort(reverse=True)
    if not scored:
        return _refuse(surface, [])
    best_score, best_id, best_alias = scored[0]
    thr = N.org_threshold(norm, best_alias)
    cands = [{"entity_id": e, "alias": a, "score": round(s, 3)} for s, e, a in scored[:3]]
    if best_score < thr:
        return _refuse(surface, cands)
    # two candidates within 0.05 → the clarification gate (being appropriately uncertain is a feature)
    if len(scored) > 1 and (best_score - scored[1][0]) < 0.05 and scored[1][1] != best_id:
        return {"decision": "ask", "entity_id": None, "entity_type": "supplier",
                "confidence": round(best_score, 3), "method": "org_fuzzy_ambiguous", "candidates": cands}
    if learn:                                     # write-back: the second "Kraylon Pharma" is a free lookup
        _add_alias(con, norm, "supplier", best_id, surface, "learned", round(best_score, 3))
        con.commit()
    return {"decision": "resolve", "entity_id": best_id, "entity_type": "supplier",
            "confidence": round(best_score, 3), "method": "org_fuzzy", "candidates": cands}


def _hit(row, conf, method):
    return {"decision": "resolve", "entity_id": row["entity_id"], "entity_type": row["entity_type"],
            "confidence": conf, "method": method, "candidates": []}


def _refuse(surface, cands):
    return {"decision": "refuse", "entity_id": None, "entity_type": "supplier",
            "confidence": cands[0]["score"] if cands else 0.0, "method": "org_no_match",
            "reason": f"no supplier resembles {surface!r} above threshold", "candidates": cands}
