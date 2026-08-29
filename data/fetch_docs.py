"""The unstructured half — real documents, fetched and cached as plain text.

Two corpora, deliberately different in genre, both tied to firms that appear in the
structured tables so cross-source questions are genuine rather than staged:

  contracts/        SEC EDGAR EX-10 supply agreements. Long (9k-17k words), heavily
                    cross-referenced, with [***] Reg S-K redactions. These carry the
                    obligations: delivery terms, remedies, termination, force majeure.

  warning_letters/  FDA CGMP warning letters. Short (1.5-2.5k words), numbered violations
                    with CFR citations, (b)(4) FOIA redactions, an FEI facility number.
                    These carry the events: what actually went wrong at a named firm.

Access notes learned the hard way, encoded here as policy:
  * SEC requires a descriptive User-Agent and asks for <=10 req/s. We use 1 req/s.
  * EDGAR full-text search (efts.sec.gov) covers 2001+ and caps reported totals at 10,000.
  * FDA's CDN (Akamai) will start returning a 10-byte "Not found." block page under
    sustained scraping, and the block outlasts the request that triggered it. We therefore
    crawl slowly, detect the block signature explicitly rather than mistaking it for a
    genuine 404, and stop early instead of hammering. Anything already cached is kept.
"""
from __future__ import annotations
import gzip
import html
import json
import sqlite3
from collections import Counter
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from triage.build.resolver import split_parent

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
CONTRACTS = os.path.join(CORPUS, "contracts")
LETTERS = os.path.join(CORPUS, "warning_letters")
SOURCES = os.path.join(HERE, "sources")

# SEC rejects any automated request whose User-Agent lacks a real contact address, with a
# 403 body reading "Your Request Originates from an Undeclared Automated Tool". Set
# SEC_CONTACT_EMAIL before running; there is no working default, by design -- the contact
# is yours to declare, not ours to guess.
def sec_contact() -> str:
    """Read at call time, not import time, and from `.env` as well as the environment.

    Import-time capture meant a value put in `.env` after the module loaded was invisible,
    and `.env` is where this project already keeps ANTHROPIC_API_KEY — so a contributor had
    two different places to configure two secrets for no reason.
    """
    from triage.core.llm import load_env
    load_env()
    return os.environ.get("SEC_CONTACT_EMAIL", "").strip()


def sec_ua() -> str:
    contact = sec_contact()
    return f"supplier-triage/0.2 (research; {contact})" if contact else ""


def require_sec_contact() -> None:
    if not sec_contact():
        raise SystemExit(
            "SEC_CONTACT_EMAIL is not set.\n\n"
            "  SEC's fair-access policy requires a real contact address in the User-Agent.\n"
            "  Without one, every Archives request comes back 403.\n\n"
            "  Put YOUR OWN address in .env, next to the API key:\n"
            "      echo \"SEC_CONTACT_EMAIL=you@example.com\" >> .env\n\n"
            "  Or export it for one run:\n"
            "      SEC_CONTACT_EMAIL=you@example.com python -m data.fetch_docs contracts filings\n\n"
            "  You only need this to REFRESH the corpus. data/raw_html/ is committed, so\n"
            "  `python -m data.build` works from a clean clone with no network at all.")
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
FDA_WL_BASE = ("https://www.fda.gov/inspections-compliance-enforcement-and-criminal-"
               "investigations/warning-letters")
FDA_WL_INDEX = ("https://www.fda.gov/inspections-compliance-enforcement-and-criminal-"
                "investigations/compliance-actions-and-activities/warning-letters")

# EDGAR full-text queries chosen to land on pharma/API supply agreements specifically.
EDGAR_QUERIES = [
    '"supply agreement" "active pharmaceutical ingredient"',
    '"manufacturing and supply agreement" "drug product"',
    '"supply agreement" "current good manufacturing"',
    '"commercial supply agreement" "specifications"',
]


def _fetch(url: str, ua: str, timeout: int = 60) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={
        "User-Agent": ua, "Accept-Encoding": "identity", "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() if e.fp else b""
    except Exception:
        return 0, b""


def _blocked(status: int, body: bytes) -> bool:
    """FDA's edge returns a tiny 'Not found.' body when it is throttling, which is NOT the
    same as a real missing page. Treating them alike would silently truncate the corpus."""
    return status in (403, 429) or (len(body) < 64 and b"Not found" in body)


# EDGAR wraps every disseminated document in an SGML header before the content:
#
#     <TYPE>EX-10
#     <SEQUENCE>4
#     <FILENAME>ex10-275.txt
#     <DESCRIPTION>EXHIBIT 10.275
#     <TEXT>
#        ...the actual agreement...
#     </TEXT>
#
# Replacing every tag with a space turns those four lines into prose — "EX-10 4 ex10-275.txt
# EXHIBIT 10.275" — which then gets chunked, indexed and retrieved as though it were contract
# language. The header is machine metadata; the document is what is inside <TEXT>.
_EDGAR_TEXT = re.compile(r"(?is)<TEXT>(.*?)(?:</TEXT>|\Z)")


def strip_edgar_header(t: str) -> str:
    m = _EDGAR_TEXT.search(t)
    return m.group(1) if m else t


def _table_to_text(html_table: str) -> str:
    """A table rendered as delimited rows rather than flattened into a word soup.

    `</tr>` -> newline and `<td>` -> space turns a supply schedule into an undelimited run
    of numbers, and nothing downstream can tell which figure belonged to which column. Rows
    and cells are cheap to keep and impossible to recover once lost.
    """
    rows = []
    for row in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", html_table):
        cells = [re.sub(r"(?s)<[^>]+>", " ", c) for c in
                 re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", row)]
        cells = [html.unescape(c).replace("\xa0", " ") for c in cells]
        cells = [" ".join(c.split()) for c in cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


RAW_DIR = os.path.join(HERE, "raw_html")


def save_raw(doc_id: str, raw: bytes) -> str:
    """The markup is the SOURCE. What we make of it is not.

    Parsing is a decision — the EDGAR header, paragraph boundaries, tables — and every one
    of those has been revised. Keeping only the parsed output makes each revision cost a
    re-fetch from an API that rate-limits and blocks repeat crawlers, and means the thing
    under version control is a derived artefact while its input is gone.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{doc_id}.html")
    with open(path, "wb") as f:
        f.write(raw)
    return path


def html_to_text(raw: bytes) -> str:
    """Markup to text, keeping the boundaries the markup encoded.

    The block structure is the only reliable record of where a section starts. Flattening it
    and then recovering headings with regexes over the result does not work — 639 of 968
    stored headings turned out to be body text, because the wrapping that made a heading
    identifiable was gone before anything looked for one.
    """
    t = raw.decode("utf-8", errors="ignore")
    t = re.sub(r"(?s)<(script|style|noscript).*?</\1>", " ", t)
    t = re.sub(r"(?s)<!--.*?-->", " ", t)
    t = strip_edgar_header(t)

    # Tables first, before tag-stripping can destroy their rows and cells.
    t = re.sub(r"(?is)<table[^>]*>.*?</table>",
               lambda m: "\n\n" + _table_to_text(m.group(0)) + "\n\n", t)

    # A block close is a PARAGRAPH break, not a line break. Chunking splits on blank lines,
    # so collapsing these to "\n" hid every boundary the document actually declared.
    t = re.sub(r"(?i)</(p|div|tr|li|h[1-6]|blockquote)>", "\n\n", t)
    t = re.sub(r"(?i)<br\s*/?>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = t.replace("\xa0", " ").replace("​", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ------------------------------------------------------------------ EDGAR contracts
def edgar_search(query: str, limit: int = 40) -> list[dict]:
    """Full-text search. Returns hits carrying CIK + accession:filename, which is all we
    need to build an Archives URL."""
    out, seen = [], set()
    for from_ in range(0, limit, 10):
        url = ("https://efts.sec.gov/LATEST/search-index?q="
               + urllib.parse.quote(query) + f"&from={from_}")
        status, body = _fetch(url, sec_ua())
        if status != 200 or not body:
            break
        try:
            hits = json.loads(body)["hits"]["hits"]
        except Exception:
            break
        if not hits:
            break
        for h in hits:
            ft = (h["_source"].get("file_type") or "")
            if not ft.startswith("EX-10"):        # we want the exhibit, not the 8-K wrapper
                continue
            if h["_id"] in seen:
                continue
            seen.add(h["_id"])
            out.append(h)
        time.sleep(1.0)                            # SEC fair-access
    return out


def edgar_doc_url(hit: dict) -> str | None:
    try:
        acc, fn = hit["_id"].split(":", 1)
        cik = hit["_source"]["ciks"][0].lstrip("0")
    except Exception:
        return None
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{fn}"


def fetch_contracts(target: int = 20) -> list[dict]:
    os.makedirs(CONTRACTS, exist_ok=True)
    manifest, seen_cik = [], set()
    for q in EDGAR_QUERIES:
        if len(manifest) >= target:
            break
        for hit in edgar_search(q):
            if len(manifest) >= target:
                break
            src = hit["_source"]
            cik = src["ciks"][0]
            if cik in seen_cik:                    # one agreement per registrant, for variety
                continue
            url = edgar_doc_url(hit)
            if not url:
                continue
            acc, fn = hit["_id"].split(":", 1)
            doc_id = f"CONTRACT-{acc.replace('-', '')}"
            path = os.path.join(CONTRACTS, f"{doc_id}.txt")
            if not os.path.exists(path):
                status, body = _fetch(url, sec_ua())
                time.sleep(1.0)
                if status != 200 or len(body) < 2000:
                    continue
                save_raw(doc_id, body)
                text = html_to_text(body)
                if len(text.split()) < 1500:       # too short to be a real agreement
                    continue
                with open(path, "w") as f:
                    f.write(text)
            else:
                text = open(path).read()
            seen_cik.add(cik)
            names = src.get("display_names") or [""]
            manifest.append({
                "doc_id": doc_id, "doc_type": "supply_agreement",
                "registrant": names[0], "cik": cik, "file_type": src.get("file_type"),
                "file_date": src.get("file_date"), "source_url": url,
                "words": len(text.split()),
                "redactions": len(re.findall(r"\[\s*\*{1,3}\s*\]", text)),
            })
            print(f"    {doc_id}  {names[0][:44]:<44} {len(text.split()):>6}w")
    return manifest


# ------------------------------------------------------------------ FDA warning letters
def letter_slugs_from(page_html: str) -> list[str]:
    pat = r"/inspections-compliance-enforcement-and-criminal-investigations/warning-letters/([a-z0-9][a-z0-9-]{8,})"
    bad = {"about-warning-and-close-out-letters"}
    return [s for s in dict.fromkeys(re.findall(pat, page_html)) if s not in bad]


def fetch_warning_letters(target: int = 150, delay: float = 3.0) -> list[dict]:
    """Crawl the public warning-letter listing, then each letter. Slow by design: the FDA
    edge throttles aggressively, and a partial-but-honest corpus beats a truncated one that
    silently looks complete."""
    os.makedirs(LETTERS, exist_ok=True)
    manifest: list[dict] = []
    slugs: list[str] = []

    for page in range(0, 8):
        url = FDA_WL_INDEX if page == 0 else f"{FDA_WL_INDEX}?page={page}"
        status, body = _fetch(url, BROWSER_UA)
        if _blocked(status, body):
            print(f"    [blocked at listing page {page}] FDA edge is throttling; "
                  f"keeping {len(slugs)} slugs found so far")
            break
        if status != 200:
            break
        found = letter_slugs_from(body.decode("utf-8", errors="ignore"))
        new = [s for s in found if s not in slugs]
        slugs.extend(new)
        print(f"    listing page {page}: +{len(new)} slugs (total {len(slugs)})")
        if not new:
            break
        time.sleep(delay)

    for slug in slugs[:target]:
        path = os.path.join(LETTERS, f"WL-{slug}.txt")
        if os.path.exists(path):
            text = open(path).read()
        else:
            status, body = _fetch(f"{FDA_WL_BASE}/{slug}", BROWSER_UA)
            if _blocked(status, body):
                print(f"    [blocked on {slug}] stopping letter crawl; "
                      f"{len(manifest)} letters cached")
                break
            if status != 200:
                continue
            save_raw(doc_id, body)
            text = extract_letter_body(html_to_text(body))
            if len(text.split()) < 300:
                continue
            with open(path, "w") as f:
                f.write(text)
            time.sleep(delay)
        manifest.append({
            "doc_id": f"WL-{slug}", "doc_type": "warning_letter", "slug": slug,
            "source_url": f"{FDA_WL_BASE}/{slug}",
            "firm_hint": slug_to_firm(slug), "fei": extract_fei(text),
            "cfr_citations": sorted(set(re.findall(r"21 CFR \d+\.\d+(?:\([a-z0-9]\))*", text))),
            "words": len(text.split()),
            "redactions": len(re.findall(r"\(b\)\(\d\)", text)),
        })
    return manifest


def extract_letter_body(text: str) -> str:
    """Strip the FDA site chrome. Letters reliably open with a salutation and close before
    the site footer, so anchor on those rather than on brittle CSS structure."""
    m = re.search(r"\n\s*(Dear[^\n]{0,120})", text)
    if m:
        text = text[m.start():]
    for marker in ("Content current as of", "Follow FDA", "More Warning Letters",
                   "Related Information"):
        i = text.find(marker)
        if i > 500:
            text = text[:i]
    return text.strip()


def slug_to_firm(slug: str) -> str:
    """'sun-pharmaceutical-industries-limited-halol-685253-12202023' -> firm-ish name.
    Trailing numeric id and date are FDA's, not part of the name."""
    parts = re.sub(r"-\d{5,}-\d{6,}$", "", slug).split("-")
    return " ".join(p.capitalize() for p in parts)


def extract_fei(text: str) -> str | None:
    m = re.search(r"FEI[: ]+(\d{7,12})", text)
    return m.group(1) if m else None


def main() -> None:
    os.makedirs(SOURCES, exist_ok=True)
    manifest: dict[str, list] = {}
    which = sys.argv[1:] or ["contracts", "filings", "letters"]

    if {"contracts", "filings"} & set(which):
        require_sec_contact()
    if "contracts" in which:
        print("EDGAR supply agreements -> data/corpus/contracts/")
        manifest["contracts"] = fetch_contracts()
        print(f"  contracts      {len(manifest['contracts']):>6}")
    if "filings" in which:
        print("EDGAR 10-K supply-risk extracts (overlap firms) -> data/corpus/filings/")
        manifest["filings"] = fetch_overlap_filings()
        print(f"  filings        {len(manifest['filings']):>6}")
    if "letters" in which:
        print("FDA warning letters -> data/corpus/warning_letters/")
        manifest["warning_letters"] = fetch_warning_letters()
        print(f"  letters        {len(manifest['warning_letters']):>6}")

    path = os.path.join(SOURCES, "doc_manifest.json")
    existing = {}
    if os.path.exists(path):
        existing = json.load(open(path))
    existing.update(manifest)
    with open(path, "w") as f:
        json.dump(existing, f, indent=1)
    print(f"manifest -> {os.path.relpath(path, HERE)}")




# ------------------------------------------------------- EDGAR filings for OVERLAP firms
# The generic EX-10 pull above gives real contract language, but relevance ranking drifts
# toward small biotechs that never appear in the shortage tables. We also want filings from
# the firms that DO appear, so their documents and their structured rows describe the same
# entities. That overlap is the whole point: without it, "cross-source" questions are two
# unrelated lookups wearing a trenchcoat.
#
# Which firms those are is DERIVED from the database, not listed here. We take the firms
# with the most shortage records and try each as an EDGAR entity name; the ones that are SEC
# registrants come back with filings and the rest simply do not. Nothing hard-codes that
# Pfizer is public and Hikma is not — EDGAR answers that question for us.
FILINGS = os.path.join(CORPUS, "filings")

# Risk-factor prose is long and mostly irrelevant; these are the supply-chain-bearing themes.
_SUPPLY_RISK = re.compile(
    r"supply|supplier|manufactur|shortage|recall|API|active pharmaceutical|"
    r"third[- ]party|inspection|warning letter|cGMP|good manufacturing|disrupt|interrupt",
    re.I)


def edgar_entity_search(entity: str, query: str, forms: str | None = None) -> list[dict]:
    url = ("https://efts.sec.gov/LATEST/search-index?q=" + urllib.parse.quote(query)
           + "&entityName=" + urllib.parse.quote(entity))
    if forms:
        url += "&forms=" + urllib.parse.quote(forms)
    status, body = _fetch(url, sec_ua())
    time.sleep(1.0)
    if status != 200 or not body:
        return []
    try:
        return json.loads(body)["hits"]["hits"]
    except Exception:
        return []


def extract_risk_factors(text: str) -> str:
    """Pull Item 1A out of a 10-K.

    Naive approaches fail in two ways that are easy to miss: the table of contents repeats
    every item heading (so the first match is a TOC line with no body), and later sections
    cross-reference "see Item 1A" (so the last match starts past the section). Both produce
    text that looks extracted but is the wrong span -- in testing, a naive last-match landed
    in Item 7A. So: enumerate every 1A start and every plausible terminator, and keep the
    (start, end) pair spanning the most text. The real section is by far the longest.
    """
    # `|` is in the separator class because a 10-K's table of contents is an HTML TABLE,
    # and cells are rendered as delimited columns rather than flattened into a word run —
    # "Item 1A. | | Risk Factors | | | 26 |". Without it the pattern matches nothing and the
    # extraction returns an empty section, silently.
    def is_toc_entry(i: int) -> bool:
        """A table-of-contents row, distinguished by its PAGE NUMBER.

        The docstring above warns that the TOC repeats every item heading. Being in a table
        cannot be the test — one 10-K puts the real heading in a table too, rendering it as
        "ITEM | 1A. RISK FACTORS", so a guard keyed on the cell delimiter rejected the
        genuine section and returned nothing at all. What a contents row has and a heading
        does not is the page it points at:

            Item 1A. | | Risk Factors | | | 26 |     <- contents
            ITEM | 1A. RISK FACTORS                  <- the section
        """
        line_start = text.rfind("\n", 0, i) + 1
        line_end = text.find("\n", i)
        line = text[line_start: line_end if line_end != -1 else len(text)].strip()
        return bool(re.search(r"\d+\s*\|?\s*$", line))

    # `[\s|]` between "Item" and "1A" as well as after it: a heading laid out in a table is
    # rendered "ITEM | 1A. RISK FACTORS", with the delimiter inside the item number itself.
    starts = [m.start() for m in
              re.finditer(r"Item[\s|]*1A[.:|\s—–-]{0,8}\s*Risk\s*Factors", text, re.I)
              if not is_toc_entry(m.start())]
    if not starts:
        return ""
    enders = [m.start() for m in re.finditer(
        r"Item[\s|]*1B[.:|\s—–-]{0,8}\s*Unresolved|Item[\s|]*2[.:|\s—–-]{0,8}\s*Propert"
        r"|Item[\s|]*7[.:|\s—–-]{0,8}\s*Management|Item[\s|]*7A[.:|\s—–-]{0,8}\s*Quantitative",
        text, re.I)]
    # A cross-reference reads "Item 1A. Risk Factors for a description of..." -- lowercase
    # continuation. The real heading is followed by a capitalised sentence or subheading.
    def is_crossref(i: int) -> bool:
        after = text[i:i + 220]
        after = re.sub(r"(?i)^Item\s*1A[.:\s—–-]{0,4}\s*Risk\s*Factors", "", after).lstrip()
        return bool(re.match(r"(for|in|of|and|to|see|above|below|beginning)\b", after))

    candidates = [s_ for s_ in starts if not is_crossref(s_)] or starts
    best, best_len = "", 0
    for st in candidates:
        after = [e for e in enders if e > st]
        en = min(after) if after else len(text)
        if en - st > best_len:
            best_len, best = en - st, text[st:en]
    return best.strip()


def supply_risk_paragraphs(section: str, min_words: int = 40, block_words: int = 250) -> list[str]:
    """Keep only paragraphs that actually bear on supply chain. A 10-K risk section runs
    30k+ words, most of it about tax, litigation, and share price -- indexing all of it
    would bury the retrievable signal."""
    # `block_words` is the real knob, and it is not cosmetic: the test below asks for two
    # supply terms per block, so how much survives is a direct function of how big a block
    # is. The filter was written when `</p>` flattened to a single newline and several
    # paragraphs ran together -- median block 837 words. Giving each `<p>` its own block cut
    # that to 35, at which size almost nothing can hold two terms, and 43% of the risk text
    # was dropped. So blocks are re-merged to a measured unit rather than left as tags fell:
    # a risk factor in these filings runs a median of 400 words (lower quartile 217), and 250
    # sits under that, big enough to carry the terms and small enough to rarely fuse two
    # unrelated factors. Note there is no size-free version of this -- a rate test does not
    # bind, since two matches in <=400 words already clears any sane density.
    raw = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
    paras, buf = [], []
    for p in raw:
        buf.append(p)
        if sum(len(b.split()) for b in buf) >= block_words:
            paras.append(" ".join(buf))
            buf = []
    if buf:
        paras.append(" ".join(buf))

    out = []
    for p in paras:
        if len(p.split()) < min_words:
            continue
        if len(_SUPPLY_RISK.findall(p)) >= 2:
            out.append(re.sub(r"\s+", " ", p))
    return out


def top_shortage_firms(limit: int = 25) -> list[str]:
    """Candidate registrants, ranked by how much of the structured data they account for.

    Reads the database if it has been built, and falls back to the raw snapshot so this
    still works on a clean clone where ingest has not run yet.
    """
    db_path = os.path.join(HERE, "supply_qa.db")
    if os.path.exists(db_path):
        con = sqlite3.connect(db_path)
        try:
            rows = con.execute("""
                SELECT f.name, count(*) n FROM shortages s
                JOIN firms f ON f.firm_id = s.firm_id
                GROUP BY f.firm_id ORDER BY n DESC LIMIT ?""", (limit,)).fetchall()
            if rows:
                return [r[0] for r in rows]
        finally:
            con.close()
    path = os.path.join(SOURCES, "fda_shortages.json.gz")
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = json.load(f)
    counts = Counter((r.get("company_name") or "").strip() for r in rows)
    counts.pop("", None)
    return [n for n, _ in counts.most_common(limit)]


def edgar_entity_name(firm_name: str) -> str:
    """EDGAR matches on the registrant's own name, which omits the local-subsidiary and
    parent decoration FDA carries. Strip the parent clause and keep the leading tokens —
    'Hospira, Inc., a Pfizer Company' -> 'Hospira'. This is string surgery on a known
    syntactic shape, not a lookup table."""
    base, _ = split_parent(firm_name)
    base = re.sub(r"[,.].*$", "", base).strip()
    return " ".join(base.split()[:3])


def fetch_overlap_filings(max_firms: int = 25, want: int = 8) -> list[dict]:
    """One recent 10-K risk-factor extract per firm that is both prominent in the shortage
    data and an SEC registrant."""
    os.makedirs(FILINGS, exist_ok=True)
    manifest, seen_cik = [], set()
    for firm_name in top_shortage_firms(max_firms):
        if len(manifest) >= want:
            break
        entity = edgar_entity_name(firm_name)
        if len(entity) < 3:
            continue
        hits = edgar_entity_search(entity, '"risk factors" "supply"', forms="10-K")
        picked = next((h for h in hits
                       if (h["_source"].get("file_type") or "").upper() == "10-K"), None)
        if not picked:
            print(f"    {entity:<16} no 10-K on EDGAR (not a registrant)")
            continue
        src = picked["_source"]
        if src["ciks"][0] in seen_cik:
            continue
        url = edgar_doc_url(picked)
        doc_id = f"RISK-{re.sub(r'[^A-Za-z0-9]', '', entity)}-{src.get('file_date', '')[:4]}"
        path = os.path.join(FILINGS, f"{doc_id}.txt")
        if os.path.exists(path):
            text = open(path).read()
        else:
            status, body = _fetch(url, sec_ua(), timeout=120)
            time.sleep(1.0)
            if status != 200 or len(body) < 10000:
                print(f"    {entity:<16} fetch failed ({status})")
                continue
            save_raw(doc_id, body)
            paras = supply_risk_paragraphs(extract_risk_factors(html_to_text(body)))
            if not paras:
                print(f"    {entity:<16} no supply-risk paragraphs found")
                continue
            text = "\n\n".join(paras)
            with open(path, "w") as f:
                f.write(text)
        seen_cik.add(src["ciks"][0])
        manifest.append({
            "doc_id": doc_id, "doc_type": "risk_factors",
            "registrant": (src.get("display_names") or [""])[0], "cik": src["ciks"][0],
            "entity": entity, "fda_firm_name": firm_name,
            "file_date": src.get("file_date"), "source_url": url,
            "words": len(text.split()), "paragraphs": text.count("\n\n") + 1,
        })
        print(f"    {doc_id:<26} {len(text.split()):>6}w   <- FDA firm {firm_name[:34]!r}")
    return manifest


if __name__ == "__main__":
    main()
