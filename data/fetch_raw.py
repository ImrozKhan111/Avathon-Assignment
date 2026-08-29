"""Fetch the original markup for the documents already in the manifest.

Distinct from `fetch_docs.py`, which searches EDGAR afresh and would return a DIFFERENT set
of filings — a different corpus, a dead extraction cache and every eval number moved. This
takes the documents we already have and pulls the HTML they were made from, so the corpus is
unchanged and only its fidelity improves.

    python -m data.fetch_raw

Needs SEC_CONTACT_EMAIL (see .env). Writes data/raw_html/<doc_id>.html, which is committed:
the markup is the source, and it must be complete for EVERY document — a corpus half in one
format and half in another makes the build depend on which files happen to be present.
"""
from __future__ import annotations
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(HERE, "sources")
RAW_DIR = os.path.join(HERE, "raw_html")

PAUSE = 0.3          # SEC fair access: under 10 requests a second, politely


def _get(url: str, ua: str, timeout: int = 60) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={
        "User-Agent": ua, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            if r.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception:
        return 0, b""


def document_url(dir_url: str, ua: str) -> str | None:
    """The exhibit inside a filing directory. The manifest stores the directory, not the
    file, so the listing has to be read; the largest document that is not an index is it."""
    status, body = _get(dir_url, ua)
    if status != 200:
        return None
    names = re.findall(r'href="([^"]+\.(?:txt|htm|html))"',
                       body.decode("utf-8", "ignore"), re.I)
    cands = [n for n in names if not re.search(r"index|\.json", n, re.I)]
    if not cands:
        return None
    best = max(cands, key=len)
    return best if best.startswith("http") else "https://www.sec.gov" + best


def main() -> int:
    sys.path.insert(0, os.path.dirname(HERE))
    from data.fetch_docs import require_sec_contact, sec_ua
    require_sec_contact()
    ua = sec_ua()

    manifest = json.load(open(os.path.join(SOURCES, "doc_manifest.json")))
    entries = [e for group in manifest.values() for e in group]
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"{len(entries)} documents in the manifest", flush=True)

    ok = skipped = failed = 0
    for e in entries:
        out = os.path.join(RAW_DIR, e["doc_id"] + ".html.gz")
        if os.path.exists(out) and os.path.getsize(out) > 500:
            skipped += 1
            continue
        url = e.get("source_url", "")
        if not url:
            print(f"  MISS {e['doc_id']}  no source_url in the manifest", flush=True)
            failed += 1
            continue
        time.sleep(PAUSE)
        doc = url if re.search(r"\.(txt|htm|html)$", url, re.I) else document_url(url, ua)
        if not doc:
            print(f"  MISS {e['doc_id']}  no document under {url}", flush=True)
            failed += 1
            continue
        time.sleep(PAUSE)
        status, body = _get(doc, ua)
        if status != 200 or len(body) < 500:
            print(f"  MISS {e['doc_id']}  HTTP {status}", flush=True)
            failed += 1
            continue
        # Gzipped on the way in. A 10-K is 4.5 MB of markup and 9% of that compressed;
        # committing the source is only affordable because HTML compresses this well.
        with gzip.open(out, "wb", compresslevel=9) as f:
            f.write(body)
        ok += 1
        print(f"  ok   {e['doc_id']:<32}{len(body):>9,} bytes", flush=True)

    print(f"\nfetched {ok}, already had {skipped}, failed {failed}", flush=True)
    if failed:
        print("The markup must be COMPLETE before the build switches to it — a partial\n"
              "corpus makes the build depend on which files happen to be present.", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
