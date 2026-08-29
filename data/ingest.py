"""Cached FDA/EDGAR snapshots -> SQLite. The only module that writes the database.

Reads exclusively from `data/sources/` and `data/corpus/`; never touches the network. That
separation is what keeps the build reproducible: `fetch_*.py` is the only non-deterministic
step, it runs rarely, and its output is committed.

Real data brings problems the synthetic generator never had, all handled here rather than
papered over:

  * Two date formats. Shortages use MM/DD/YYYY, enforcement uses YYYYMMDD. Both become
    ISO-8601 so date arithmetic works across tables; unparseable values become NULL rather
    than a silently wrong epoch.
  * Firms are named inconsistently across feeds ("Hospira, Inc., a Pfizer Company" in
    shortages vs "Hospira Inc" in recalls). Resolution happens once, at ingest, into a
    `firms` table that every other table references by id.
  * Missingness is real and preserved. `shortage_reason` is frequently absent; writing ""
    would make "reason unknown" indistinguishable from "reason was blank", so NULL stays NULL.
  * Recalls cover the whole drug market, not just our firms. We keep all of them but resolve
    firm_id where possible, so a question can scope to known firms without silently dropping
    the rest.
"""
from __future__ import annotations
import gzip
import json
import os
import re
import sqlite3
import datetime as dt

from triage.entities import normalize as nz
from triage.entities.resolver import NameResolver, split_parent, words

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(HERE, "sources")
CORPUS = os.path.join(HERE, "corpus")
DB_PATH = os.path.join(HERE, "supply_qa.db")

SCHEMA = """
DROP TABLE IF EXISTS firms;      DROP TABLE IF EXISTS shortages;
DROP TABLE IF EXISTS recalls;    DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS documents;  DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS entity_alias;

CREATE TABLE firms (
  firm_id      TEXT PRIMARY KEY,   -- canonical, derived from the normalised name
  name         TEXT NOT NULL,      -- the most complete surface form we saw
  norm_name    TEXT NOT NULL,      -- normalize_org output; the grouping key
  parent       TEXT,               -- stated corporate parent, e.g. Pfizer for Hospira
  n_aliases    INTEGER DEFAULT 0,  -- distinct surface forms collapsed into this firm
  match_tokens TEXT,               -- high-IDF tokens that identify this firm in free text
  is_registrant INTEGER DEFAULT 0, -- has a document in our corpus (derived, not declared)
  cik          TEXT);

-- Every surface form the resolver saw, and which firm it resolved to. This is the audit
-- trail for entity resolution: it lets you see exactly which spellings were merged, and it
-- is what question-time firm matching looks up instead of re-deriving a normalisation.
CREATE TABLE entity_alias (
  surface   TEXT,               -- verbatim, as some feed wrote it
  surface_norm TEXT,            -- casefolded/punctuation-stripped, for lookup
  firm_id   TEXT,
  n_tokens  INTEGER,
  FOREIGN KEY(firm_id) REFERENCES firms(firm_id));
CREATE INDEX idx_alias_norm ON entity_alias(surface_norm);
CREATE INDEX idx_alias_firm ON entity_alias(firm_id);

CREATE TABLE shortages (
  shortage_id   TEXT PRIMARY KEY,
  firm_id       TEXT,
  company_name  TEXT,              -- surface form as filed, kept for provenance
  generic_name  TEXT,
  norm_drug     TEXT,              -- dose form stripped, for joining across feeds
  dosage_form   TEXT,
  presentation  TEXT,
  status        TEXT,              -- Current / Resolved / To Be Discontinued / Discontinued
  availability  TEXT,
  shortage_reason TEXT,            -- NULL when FDA gave none; do not coalesce to ''
  therapeutic_category TEXT,
  package_ndc   TEXT,
  labeler_code  TEXT,
  initial_posting_date TEXT,       -- ISO-8601
  update_date   TEXT,
  update_type   TEXT,
  FOREIGN KEY(firm_id) REFERENCES firms(firm_id));

CREATE TABLE recalls (
  recall_number TEXT PRIMARY KEY,
  firm_id       TEXT,
  recalling_firm TEXT,
  classification TEXT,             -- Class I / II / III
  status        TEXT,
  reason_for_recall TEXT,          -- free text; the retrievable prose on this table
  product_description TEXT,
  norm_drug     TEXT,
  distribution_pattern TEXT,
  voluntary_mandated TEXT,
  product_quantity TEXT,
  city TEXT, state TEXT, country TEXT,
  recall_initiation_date TEXT,     -- ISO-8601
  center_classification_date TEXT,
  termination_date TEXT,
  report_date TEXT,
  FOREIGN KEY(firm_id) REFERENCES firms(firm_id));

CREATE TABLE products (
  product_ndc  TEXT PRIMARY KEY,
  firm_id      TEXT,
  labeler_name TEXT,
  labeler_code TEXT,
  generic_name TEXT,
  norm_drug    TEXT,
  brand_name   TEXT,
  dosage_form  TEXT,
  route        TEXT,
  marketing_category TEXT,
  product_type TEXT,
  marketing_start_date TEXT,
  FOREIGN KEY(firm_id) REFERENCES firms(firm_id));

CREATE TABLE documents (
  doc_id     TEXT PRIMARY KEY,
  doc_type   TEXT,                 -- supply_agreement / risk_factors / warning_letter
  title      TEXT,
  firm_id    TEXT,                 -- NULL for generic contracts with no firm in our universe
  registrant TEXT,
  cik        TEXT,
  file_date  TEXT,
  source_url TEXT,
  n_words    INTEGER,
  n_chunks   INTEGER,
  FOREIGN KEY(firm_id) REFERENCES firms(firm_id));

CREATE TABLE chunks (
  chunk_id  TEXT PRIMARY KEY,
  doc_id    TEXT,
  ord       INTEGER,
  heading   TEXT,                  -- the clause/section TITLE, trimmed (see clean_heading)
  text      TEXT,
  n_words   INTEGER,
  -- Provenance: where this chunk sits in the source document. Without it a citation in an
  -- answer resolves to a stored copy rather than to a span anyone can go and check.
  start_char INTEGER,
  end_char   INTEGER,
  FOREIGN KEY(doc_id) REFERENCES documents(doc_id));

CREATE INDEX idx_short_firm ON shortages(firm_id);
CREATE INDEX idx_short_drug ON shortages(norm_drug);
CREATE INDEX idx_recall_firm ON recalls(firm_id);
CREATE INDEX idx_recall_drug ON recalls(norm_drug);
CREATE INDEX idx_prod_firm ON products(firm_id);
CREATE INDEX idx_chunk_doc ON chunks(doc_id);
"""


# ----------------------------------------------------------------- value normalisation
def iso_date(v) -> str | None:
    """openFDA mixes MM/DD/YYYY (shortages) and YYYYMMDD (enforcement). Anything we cannot
    parse becomes NULL — a wrong date silently poisons every duration metric downstream."""
    if not v:
        return None
    s = str(v).strip()
    for fmt in ("%m/%d/%Y", "%Y%m%d", "%Y-%m-%d", "%m/%d/%y"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def clean(v) -> str | None:
    """Preserve missingness. '' and 'N/A' are FDA's ways of saying nothing, and collapsing
    them into a value would make 'unknown' look like data."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.upper() in {"N/A", "NA", "NONE", "UNKNOWN", "-"}:
        return None
    return s


def _load(name: str) -> list[dict]:
    """Accept either the gzipped snapshot (what we commit) or a plain one (handy when
    hand-editing during development)."""
    gz = os.path.join(SOURCES, name + ".gz")
    if os.path.exists(gz):
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return json.load(f)
    p = os.path.join(SOURCES, name)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return []


# ----------------------------------------------------------------- firm resolution
def resolve_firms(shortages, recalls, products) -> tuple[dict, list[dict]]:
    """Cluster every observed firm surface form into firms. No curated lists anywhere —
    see `triage/entities/resolver.py` for why frequency, not a hand-written suffix list, is
    the right instrument.

    Resolving once, centrally, over ALL feeds at once is the point: if each table normalised
    independently they would disagree, and the disagreement would surface as a wrong count
    rather than an error.
    """
    surfaces = []
    for rows, key in ((shortages, "company_name"), (recalls, "recalling_firm"),
                      (products, "labeler_name")):
        surfaces += [clean(r.get(key)) or "" for r in rows]
    resolver = NameResolver.fit(surfaces)
    firms, alias_map = resolver.firms()
    return alias_map, firms


def link_documents_to_firms(docs_meta, alias_map) -> dict[str, str]:
    """Map an SEC registrant to the firm it is in the FDA tables.

    SEC identifies companies by CIK, FDA by name; no public key joins them, so the link has
    to be inferred from the names themselves. Rather than hand-write the mapping, run the
    registrant names through the SAME resolver that built the firm clusters. Whatever the
    resolver already believes about name variants is then automatically true here too.

    One fit over all registrants at once, not one per document — refitting per document is
    O(n^2) in the surface count and takes ~30s for 20 documents.
    """
    surfaces = sorted(set(alias_map))
    probes = {}
    for meta in docs_meta:
        cand = meta.get("registrant") or meta.get("entity") or ""
        # EDGAR display names carry ticker and CIK: "Teva ... (TEVA)  (CIK 0000818686)"
        cand = re.sub(r"\s*\(.*?\)\s*", " ", cand).strip()
        if cand:
            probes[meta["doc_id"]] = cand
    if not probes:
        return {}
    resolver = NameResolver.fit(surfaces + list(probes.values()))
    _, amap = resolver.firms()
    fda_firm_ids = {amap.get(s) for s in surfaces}
    out = {}
    for doc_id, cand in probes.items():
        fid = amap.get(cand)
        # accept only if the registrant landed in a cluster FDA also reported — otherwise it
        # formed a singleton of its own and we have learned nothing
        if fid and fid in fda_firm_ids:
            out[doc_id] = fid
    return out


# ----------------------------------------------------------------- document chunking
_CONTRACT_HEAD = re.compile(
    r"(?m)^\s*((?:ARTICLE|Article|Section|SECTION)\s+[0-9IVXL]+[.\d]*\s*[^\n]{0,80}|"
    r"\d{1,2}\.\d{0,2}\s+[A-Z][^\n]{3,80})$")
_LETTER_HEAD = re.compile(r"(?m)^\s*(\d{1,2}\.\s+[A-Z][^\n]{10,140})$")

# A matched clause start is not a heading — it is the whole wrapped LINE the clause begins
# on. These filings wrap at ~75 characters, so "2.01 PROCESSING. Subject to the terms and
# conditions of this Agreement, and" is one complete line and matches `^...$` in full.
# Anchoring cannot separate them; 639 of 968 stored headings were body text.
#
# What distinguishes a heading is that it is a TITLE: a numbered marker, a short capitalised
# phrase, and then a period after which the clause proper begins. Trim there.
_TITLE = re.compile(
    r"^\s*((?:ARTICLE|Article|Section|SECTION)?\s*[0-9IVXLC]+(?:\.\d+)*)"   # marker
    r"\s*[-–—:.,]?\s*"                                                       # separator
    r"([A-Z][A-Za-z0-9 &/'\-]{2,58}?)"                                       # title
    r"\s*(?:[.:]|$)")                                                        # ends at a period


def clean_heading(raw: str, limit: int = 60) -> str:
    """The title out of a matched clause line. Only the LABEL changes; where the chunk is cut
    does not, so an existing extraction cache keyed on chunk text stays valid."""
    h = " ".join((raw or "").split())
    if not h:
        return ""
    m = _TITLE.match(h)
    if m:
        return f"{m.group(1).strip()} {m.group(2).strip()}".strip()
    return h[:limit].rstrip(" .,;-")


def chunk_document(text: str, doc_type: str,
                   max_words: int = 380) -> list[tuple[str, str, int, int]]:
    """Chunk on the document's own structural boundary, then split anything still oversized.

    Contracts get Article/Section boundaries so a retrieved chunk is a complete, citable
    obligation rather than a mid-sentence window. Warning letters get their numbered
    violations. Risk-factor extracts are already paragraph-separated by the fetcher.

    Returns (heading, text, start_char, end_char). The offsets are provenance: without them
    a stored chunk cannot be located in the document it came from, so a citation in an answer
    resolves to a COPY of the text rather than to a span in the source — unverifiable, and
    impossible to show a reader in context.
    """
    def _spans(pattern) -> list[tuple[str, str, int, int]]:
        """(heading, body, start, end) for each paragraph-ish run, offsets into `text`."""
        out = []
        for m in pattern.finditer(text):
            out.append((m.start(), m.end()))
        return out

    if doc_type == "risk_factors":
        parts, pos = [], 0
        for p in text.split("\n\n"):
            start = text.index(p, pos) if p.strip() else pos
            if p.strip():
                parts.append(("", p.strip(), start, start + len(p)))
            pos = start + len(p)
    else:
        pat = _LETTER_HEAD if doc_type == "warning_letter" else _CONTRACT_HEAD
        marks = [(m.start(), m.group(1).strip()) for m in pat.finditer(text)]
        if not marks:
            parts, pos = [], 0
            for p in re.split(r"\n\s*\n", text):
                start = text.index(p, pos) if p.strip() else pos
                if p.strip():
                    parts.append(("", p.strip(), start, start + len(p)))
                pos = start + len(p)
        else:
            parts = []
            if marks[0][0] > 200:
                parts.append(("preamble", text[:marks[0][0]].strip(), 0, marks[0][0]))
            for i, (pos, head) in enumerate(marks):
                end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
                parts.append((clean_heading(head), text[pos:end].strip(), pos, end))

    out: list[tuple[str, str, int, int]] = []
    for head, body, start, end in parts:
        words = body.split()
        if not words:
            continue
        if len(words) <= max_words:
            out.append((head, body, start, end))
            continue
        # oversized section: split on sentence boundaries, carrying the heading forward so
        # every piece stays attributable to its clause. Offsets are tracked through the split
        # so each piece still points at its own span, not at the whole section.
        sents = re.split(r"(?<=[.;])\s+", body)
        cur: list[str] = []
        cur_start = start
        consumed = 0
        for sent in sents:
            if sum(len(x.split()) for x in cur) + len(sent.split()) > max_words and cur:
                joined = " ".join(cur)
                out.append((head, joined, cur_start, cur_start + len(joined)))
                cur_start += consumed
                cur, consumed = [], 0
            cur.append(sent)
            consumed += len(sent) + 1
        if cur:
            joined = " ".join(cur)
            out.append((head, joined, cur_start, cur_start + len(joined)))
    return [(h, b, s0, s1) for h, b, s0, s1 in out if len(b.split()) >= 12]


def load_documents(alias_map: dict) -> tuple[list[dict], list[dict]]:
    manifest_path = os.path.join(SOURCES, "doc_manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    docs, chunks = [], []
    folders = {"contracts": "supply_agreement", "filings": "risk_factors",
               "warning_letters": "warning_letter"}

    meta_by_id = {}
    for entries in manifest.values():
        for e in entries:
            meta_by_id[e["doc_id"]] = e

    present = []
    for folder, doc_type in folders.items():
        d = os.path.join(CORPUS, folder)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".txt"):
                present.append((os.path.join(d, fn), fn[:-4], doc_type))

    firm_by_doc = link_documents_to_firms(
        [meta_by_id.get(doc_id, {"doc_id": doc_id}) for _, doc_id, _ in present], alias_map)

    for path, doc_id, doc_type in present:
        text = open(path).read()
        meta = meta_by_id.get(doc_id, {})
        cs = chunk_document(text, doc_type)
        docs.append({
            "doc_id": doc_id, "doc_type": doc_type,
            "title": meta.get("registrant") or meta.get("firm_hint") or doc_id,
            "firm_id": firm_by_doc.get(doc_id), "registrant": meta.get("registrant"),
            "cik": meta.get("cik"), "file_date": meta.get("file_date"),
            "source_url": meta.get("source_url"),
            "n_words": len(text.split()), "n_chunks": len(cs),
        })
        for i, (head, body, start, end) in enumerate(cs):
            chunks.append({"chunk_id": f"{doc_id}#{i:03d}", "doc_id": doc_id, "ord": i,
                           "heading": head or None, "text": body,
                           "n_words": len(body.split()),
                           "start_char": start, "end_char": end})
    return docs, chunks


# ----------------------------------------------------------------- row builders
def build_shortages(rows, alias_map, drugs) -> list[dict]:
    out = []
    for i, r in enumerate(rows, 1):
        cn = clean(r.get("company_name"))
        generic = clean(r.get("generic_name"))
        ndc = clean(r.get("package_ndc"))
        out.append({
            "shortage_id": f"SHTG-{i:05d}",
            "firm_id": alias_map.get(cn) if cn else None,
            "company_name": cn,
            "generic_name": generic,
            "norm_drug": drugs.normalize(generic) if generic else None,
            "dosage_form": clean(r.get("dosage_form")),
            "presentation": clean(r.get("presentation")),
            "status": clean(r.get("status")),
            "availability": clean(r.get("availability")),
            "shortage_reason": clean(r.get("shortage_reason")),
            "therapeutic_category": ", ".join(r["therapeutic_category"])
                if isinstance(r.get("therapeutic_category"), list) else clean(r.get("therapeutic_category")),
            "package_ndc": ndc,
            "labeler_code": nz.ndc_labeler(ndc) if ndc else None,
            "initial_posting_date": iso_date(r.get("initial_posting_date")),
            "update_date": iso_date(r.get("update_date")),
            "update_type": clean(r.get("update_type")),
        })
    return out


def build_recalls(rows, alias_map, drugs) -> list[dict]:
    out, seen = [], set()
    for r in rows:
        rn = clean(r.get("recall_number"))
        if not rn or rn in seen:
            continue
        seen.add(rn)
        firm = clean(r.get("recalling_firm"))
        desc = clean(r.get("product_description")) or ""
        out.append({
            "recall_number": rn,
            "firm_id": alias_map.get(firm) if firm else None,
            "recalling_firm": firm,
            "classification": clean(r.get("classification")),
            "status": clean(r.get("status")),
            "reason_for_recall": clean(r.get("reason_for_recall")),
            "product_description": desc or None,
            "norm_drug": drugs.normalize(desc.split(",")[0]) if desc else None,
            "distribution_pattern": clean(r.get("distribution_pattern")),
            "voluntary_mandated": clean(r.get("voluntary_mandated")),
            "product_quantity": clean(r.get("product_quantity")),
            "city": clean(r.get("city")), "state": clean(r.get("state")),
            "country": clean(r.get("country")),
            "recall_initiation_date": iso_date(r.get("recall_initiation_date")),
            "center_classification_date": iso_date(r.get("center_classification_date")),
            "termination_date": iso_date(r.get("termination_date")),
            "report_date": iso_date(r.get("report_date")),
        })
    return out


def build_products(rows, alias_map, drugs) -> list[dict]:
    out, seen = [], set()
    for r in rows:
        ndc = clean(r.get("product_ndc"))
        if not ndc or ndc in seen:
            continue
        seen.add(ndc)
        lab = clean(r.get("labeler_name"))
        generic = clean(r.get("generic_name"))
        routes = r.get("route")
        out.append({
            "product_ndc": ndc,
            "firm_id": alias_map.get(lab) if lab else None,
            "labeler_name": lab,
            "labeler_code": nz.ndc_labeler(ndc),
            "generic_name": generic,
            "norm_drug": drugs.normalize(generic) if generic else None,
            "brand_name": clean(r.get("brand_name")),
            "dosage_form": clean(r.get("dosage_form")),
            "route": ", ".join(routes) if isinstance(routes, list) else clean(routes),
            "marketing_category": clean(r.get("marketing_category")),
            "product_type": clean(r.get("product_type")),
            "marketing_start_date": iso_date(r.get("marketing_start_date")),
        })
    return out


def _insert(cur, table, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    cur.executemany(
        f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
        [[r[c] for c in cols] for r in rows])


def main() -> None:
    shortages_raw = _load("fda_shortages.json")
    recalls_raw = _load("fda_recalls.json")
    products_raw = _load("fda_products.json")
    manifest_path = os.path.join(SOURCES, "doc_manifest.json")
    doc_manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}

    if not shortages_raw:
        raise SystemExit("no snapshot in data/sources/ — run `python -m data.fetch_fda` first")

    alias_map, firms = resolve_firms(shortages_raw, recalls_raw, products_raw)

    # Dose-form vocabulary comes from the feed's own dosage_form column, so drug
    # normalisation is fitted to this snapshot rather than hard-coded.
    drugs = nz.DrugNormalizer.fit(
        [r.get("dosage_form") or "" for r in shortages_raw]
        + [r.get("dosage_form") or "" for r in products_raw])

    shortages = build_shortages(shortages_raw, alias_map, drugs)
    recalls = build_recalls(recalls_raw, alias_map, drugs)
    products = build_products(products_raw, alias_map, drugs)
    docs, chunks = load_documents(alias_map)

    aliases = [{"surface": s_, "surface_norm": nz.simple_norm(s_), "firm_id": fid,
                "n_tokens": len(words(s_))}
               for s_, fid in sorted(alias_map.items())]

    # is_registrant / cik are DERIVED from what actually linked, not declared up front.
    cik_by_firm = {d["firm_id"]: d["cik"] for d in docs if d.get("firm_id") and d.get("cik")}
    for f in firms:
        f["is_registrant"] = 1 if f["firm_id"] in cik_by_firm else 0
        f["cik"] = cik_by_firm.get(f["firm_id"])

    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    cur = con.cursor()
    _insert(cur, "firms", firms)
    _insert(cur, "shortages", shortages)
    _insert(cur, "recalls", recalls)
    _insert(cur, "products", products)
    _insert(cur, "documents", docs)
    _insert(cur, "chunks", chunks)
    _insert(cur, "entity_alias", aliases)
    con.commit()

    print(f"DB -> {os.path.relpath(DB_PATH)}")
    print(f"  firms      {len(firms):>6}   ({sum(f['is_registrant'] for f in firms)} SEC registrants, "
          f"{sum(1 for f in firms if f['parent'])} with a stated parent)")
    print(f"  shortages  {len(shortages):>6}   ({sum(1 for s in shortages if s['firm_id']) } resolved to a firm)")
    print(f"  recalls    {len(recalls):>6}   ({sum(1 for r in recalls if r['firm_id'])} resolved)")
    print(f"  products   {len(products):>6}")
    print(f"  documents  {len(docs):>6}   ({sum(1 for d in docs if d['firm_id'])} tied to a firm)")
    print(f"  chunks     {len(chunks):>6}")
    print(f"  aliases    {len(aliases):>6}   ({sum(1 for f in firms if f['n_aliases'] > 1)} firms had >1 spelling)")
    print(f"  dose vocab {len(drugs.dose_tokens):>6}   (learned from dosage_form column)")
    con.close()


if __name__ == "__main__":
    main()
