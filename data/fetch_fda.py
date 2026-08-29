"""openFDA ingest — the structured half, pulled from real FDA endpoints and cached to disk.

Why cache to `data/sources/*.json` and commit it: openFDA is updated continuously (records
carry an `update_date`), so an uncached build is not reproducible from a clean clone. The
snapshot is the reproducibility boundary — `ingest.py` reads only the snapshot, never the
network, so tests and evals stay offline and deterministic.

Endpoints used (all public domain, no API key required at this volume):
  drug/shortages.json     ~1.6k  current + resolved drug shortages, with reason prose
  drug/enforcement.json   ~18k   recalls: firm, class, reason_for_recall free text
  drug/ndc.json           ~137k  product master; pulled per-firm, not wholesale

Rate limits without a key are 240 req/min and 1,000 req/day. This module makes roughly
20 + N_FIRMS requests, so a full pull sits well inside the daily budget. Set an
OPENFDA_API_KEY env var to raise the ceiling if you re-pull often.
"""
from __future__ import annotations
import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(HERE, "sources")
API = "https://api.fda.gov"
UA = "supplier-triage/0.2 (research; contact via repo)"
PAGE = 1000          # openFDA max page size
SKIP_CAP = 25000     # openFDA refuses skip beyond this; partition the query if you hit it


def _get(path: str, params: dict) -> dict:
    key = os.environ.get("OPENFDA_API_KEY")
    if key:
        params = {**params, "api_key": key}
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:            # openFDA says 404 for "no matches", not an error
                return {"results": [], "meta": {"results": {"total": 0}}}
            if e.code == 429:            # rate limited — back off and retry
                time.sleep(2 ** attempt)
                continue
            raise
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return {"results": [], "meta": {"results": {"total": 0}}}


def _paginate(path: str, search: str | None = None, cap: int = 50000) -> list[dict]:
    """Pull every record for a query, PAGE at a time, respecting openFDA's skip ceiling."""
    out: list[dict] = []
    skip = 0
    while skip < min(cap, SKIP_CAP):
        params = {"limit": PAGE, "skip": skip}
        if search:
            params["search"] = search
        body = _get(path, params)
        rows = body.get("results", [])
        if not rows:
            break
        out.extend(rows)
        total = body.get("meta", {}).get("results", {}).get("total", 0)
        skip += PAGE
        if skip >= total:
            break
        time.sleep(0.3)                  # stay well under 240/min
    return out


def _write(name: str, rows: list[dict]) -> str:
    """Snapshots are gzipped because they are committed. The recall feed is ~24MB of JSON
    and ~2MB gzipped; a repo that carries its own reproducible input should not carry the
    uncompressed form. sort_keys makes the bytes stable across runs, so re-fetching
    unchanged data produces no diff."""
    os.makedirs(SOURCES, exist_ok=True)
    p = os.path.join(SOURCES, name + ".gz")
    with gzip.open(p, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(rows, f, indent=1, sort_keys=True)
    return p


def fetch_shortages() -> list[dict]:
    rows = _paginate("drug/shortages.json")
    _write("fda_shortages.json", rows)
    print(f"  shortages      {len(rows):>6}")
    return rows


def fetch_recalls() -> list[dict]:
    """All drug enforcement (recall) records. ~18k sits under the skip ceiling, so we take
    the lot and filter at ingest — far fewer requests than querying per firm."""
    rows = _paginate("drug/enforcement.json")
    _write("fda_recalls.json", rows)
    print(f"  recalls        {len(rows):>6}")
    return rows


def firm_names(shortages: list[dict]) -> list[str]:
    """The firm universe is defined by the shortage list — that is the population the whole
    project is about. Recalls and products are then filtered to it, which keeps the corpus
    small enough to commit while guaranteeing every table shares entities with every other."""
    return sorted({(s.get("company_name") or "").strip()
                   for s in shortages if (s.get("company_name") or "").strip()})


def fetch_products(firms: list[str]) -> list[dict]:
    """NDC product master, queried per firm. 137k rows wholesale would blow past the skip
    ceiling and is mostly irrelevant; per-firm keeps it targeted and joinable."""
    seen: set[str] = set()
    out: list[dict] = []
    for i, firm in enumerate(firms, 1):
        # match on the distinctive head of the name — "Hospira, Inc., a Pfizer Company"
        # will not match a labeler_name verbatim, but "Hospira" will.
        head = firm.split(",")[0].strip()
        if len(head) < 4:
            continue
        q = urllib.parse.quote(f'"{head}"')
        rows = _paginate("drug/ndc.json", search=f"labeler_name:{q}", cap=3000)
        for r in rows:
            pid = r.get("product_id") or r.get("product_ndc")
            if pid and pid not in seen:
                seen.add(pid)
                r["_matched_firm"] = firm
                out.append(r)
        if i % 20 == 0:
            print(f"    ...{i}/{len(firms)} firms, {len(out)} products")
    _write("fda_products.json", out)
    print(f"  products       {len(out):>6}")
    return out


def main() -> None:
    print("openFDA pull -> data/sources/")
    shortages = fetch_shortages()
    recalls = fetch_recalls()
    firms = firm_names(shortages)
    print(f"  firm universe  {len(firms):>6}  (distinct company_name in shortages)")
    _write("fda_firms.json", [{"company_name": f} for f in firms])
    if "--skip-products" not in sys.argv:
        fetch_products(firms)


if __name__ == "__main__":
    main()
