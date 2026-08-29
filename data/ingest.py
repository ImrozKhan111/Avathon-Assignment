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
  -- The breadcrumb of enclosing sections, e.g. "ARTICLE II SUPPLY > 2.03 DELIVERY". A
  -- retrieved passage can then say where in the agreement it sits, not only which file.
  section_path TEXT,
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
                   max_words: int = 380) -> list[tuple[str, str, int, int, str]]:
    """Cut a document into chunks, from its STRUCTURE rather than by pattern-matching prose.

    `doctree` turns the document into sections and blocks; this packs consecutive blocks
    that share a section into a chunk, and starts a new one when the section changes or the
    chunk is full. So a boundary is always a boundary the document declared, never one a
    regex guessed at — which is what produced 639 headings that were really body text.

    Returns (heading, text, start_char, end_char, section_path). The path is the breadcrumb
    of enclosing sections, so a retrieved passage can say where in the agreement it sits
    rather than only which file it came from.
    """
    from triage import doctree

    nodes = doctree.parse(text)
    blocks = doctree.blocks(nodes)
    if not blocks:
        return []

    out: list[tuple[str, str, int, int, str]] = []
    cur: list[doctree.Node] = []

    def flush() -> None:
        if not cur:
            return
        body = "\n\n".join(n.text for n in cur)
        # The 12-word floor exists to drop prose fragments. A table row is legitimately
        # short — "Vial 10mg | $4.50" is three words — so applying that floor to tables
        # would discard every one of them.
        floor = 2 if cur[0].kind == "table" else 12
        if len(body.split()) >= floor:
            path = cur[0].path
            out.append((path[-1] if path else "", body, cur[0].start, cur[-1].end,
                        " > ".join(path)))
        cur.clear()

    for node in blocks:
        # A table is its own chunk, never packed in with prose.
        #
        # Squashing a grid into surrounding sentences loses what made it a grid: which figure
        # belonged to which column, and where one row ended. It also makes the chunk answer
        # two different questions at once, so retrieval matches it for the prose and returns
        # the table, or the reverse. Keeping it atomic costs nothing and is the only form in
        # which a table is still readable downstream.
        if node.kind == "table":
            flush()
            cur.append(node)
            flush()
            continue

        same_section = not cur or node.path == cur[0].path
        would_fit = sum(len(n.text.split()) for n in cur) + len(node.text.split()) <= max_words
        if cur and not (same_section and would_fit):
            flush()
        cur.append(node)
        # A single block larger than the budget is its own chunk; splitting mid-clause to
        # hit a word count would cut an obligation in half.
        if len(node.text.split()) >= max_words:
            flush()
    flush()
    return out


def document_source(doc_id: str, doc_type: str, fallback_path: str = "") -> str:
    """The markup a document was made from — the ONLY source the build reads.

    `data/raw_html/*.html.gz` is what EDGAR served: 21 MB of markup committed as 1.9 MB.
    Everything about a document is derived from it, and there is no fallback, deliberately.
    A fallback is how the build came to depend on which files happened to be present — the
    same commit produced 884 chunks or 792 depending on local state. Missing markup is now
    an error that names the command to fix it.

    A supply agreement is parsed whole: the exhibit IS the document. A 10-K is not — 4.5 MB
    of governance, financials and exhibits around the risk section — so `extract_risk_factors`
    finds Item 1A first. That extraction works on flattened text, so filings are flattened
    before the tree reads them.
    """
    raw = os.path.join(HERE, "raw_html", doc_id + ".html.gz")
    if not os.path.exists(raw):
        raise SystemExit(
            f"missing markup for {doc_id}: {os.path.relpath(raw)}\n"
            f"  The markup is the only source. Run: python -m data.fetch_raw")
    with gzip.open(raw, "rt", encoding="utf-8", errors="ignore") as f:
        markup = f.read()
    if doc_type == "supply_agreement":
        return markup
    from data.fetch_docs import extract_risk_factors, html_to_text, supply_risk_paragraphs
    return "\n\n".join(supply_risk_paragraphs(extract_risk_factors(html_to_text(
        markup.encode("utf-8", "ignore")))))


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

    # Documents are discovered from the MARKUP, which is the only source. Listing
    # `data/corpus/*.txt` instead meant the set of documents was decided by derived files —
    # so deleting a text file silently dropped a document whose markup was still committed.
    present = []
    raw_dir = os.path.join(HERE, "raw_html")
    for fn in sorted(os.listdir(raw_dir) if os.path.isdir(raw_dir) else []):
        if not fn.endswith(".html.gz"):
            continue
        doc_id = fn[: -len(".html.gz")]
        meta = meta_by_id.get(doc_id)
        if not meta:
            continue
        present.append((os.path.join(raw_dir, fn), doc_id, meta["doc_type"]))

    firm_by_doc = link_documents_to_firms(
        [meta_by_id.get(doc_id, {"doc_id": doc_id}) for _, doc_id, _ in present], alias_map)

    for path, doc_id, doc_type in present:
        text = document_source(doc_id, doc_type)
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
        for i, (head, body, start, end, path) in enumerate(cs):
            chunks.append({"chunk_id": f"{doc_id}#{i:03d}", "doc_id": doc_id, "ord": i,
                           "heading": head or None, "text": body,
                           "n_words": len(body.split()),
                           "start_char": start, "end_char": end,
                           "section_path": path or None})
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

    # The BM25 index is half of retrieval, and nothing in the build was creating it — it
    # existed only because tests/conftest.py made one. A clean clone that ran ingest and then
    # asked a question got the dense half alone, silently.
    from triage import retrieval
    n_fts = retrieval.build_fts(con)

    print(f"DB -> {os.path.relpath(DB_PATH)}")
    print(f"  firms      {len(firms):>6}   ({sum(f['is_registrant'] for f in firms)} SEC registrants, "
          f"{sum(1 for f in firms if f['parent'])} with a stated parent)")
    print(f"  shortages  {len(shortages):>6}   ({sum(1 for s in shortages if s['firm_id']) } resolved to a firm)")
    print(f"  recalls    {len(recalls):>6}   ({sum(1 for r in recalls if r['firm_id'])} resolved)")
    print(f"  products   {len(products):>6}")
    print(f"  documents  {len(docs):>6}   ({sum(1 for d in docs if d['firm_id'])} tied to a firm)")
    print(f"  chunks     {len(chunks):>6}   ({n_fts} indexed for BM25)")
    print(f"  aliases    {len(aliases):>6}   ({sum(1 for f in firms if f['n_aliases'] > 1)} firms had >1 spelling)")
    print(f"  dose vocab {len(drugs.dose_tokens):>6}   (learned from dosage_form column)")
    con.close()


if __name__ == "__main__":
    main()
