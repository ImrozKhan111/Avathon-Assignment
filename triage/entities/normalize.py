"""Morphology-aware normalisation. A single fuzzy threshold across all types is the actual
mistake — a near-miss on an organisation name is a typo; a near-miss on MAT-114 is a DIFFERENT
material. So each class gets its own strategy, and this module holds the deterministic pieces.
"""
from __future__ import annotations
import re

# ---- Class 1: structured identifiers — regex recognition, NEVER fuzzy -----------------------
ID_PATTERNS = {
    "supplier": re.compile(r"\bSUP-\d{4}\b"),
    "material": re.compile(r"\bMAT-\d{3}\b"),
    "po":       re.compile(r"\bPO-\d{4}-\d{4}\b"),
    "site":     re.compile(r"\bSITE-\d{2}\b"),
}
_ANY_ID = re.compile(r"\b(?:SUP-\d{4}|MAT-\d{3}|PO-\d{4}-\d{4}|SITE-\d{2})\b")


def looks_like_id(s: str) -> bool:
    return bool(_ANY_ID.fullmatch(s.strip()))


def id_type(s: str) -> str | None:
    s = s.strip()
    for t, pat in ID_PATTERNS.items():
        if pat.fullmatch(s):
            return t
    return None


# ---- Class 2: controlled vocabulary — closed, small, exact via alias table ------------------
COUNTRY_VOCAB = {
    "us": "US", "usa": "US", "united states": "US",
    "de": "DE", "germany": "DE", "deutschland": "DE",
    "in": "IN", "india": "IN",
    "ch": "CH", "switzerland": "CH",
    "ie": "IE", "ireland": "IE",
    "cn": "CN", "china": "CN",
    "jp": "JP", "japan": "JP",
}


# ---- Class 3: organisations — normalise, don't enumerate ------------------------------------
# strip legal suffixes, casefold, collapse punctuation/whitespace. One function absorbs an
# unbounded set of surface variants ("Kraylon Pharma", "Kraylon Pharmaceuticals Ltd.").
_LEGAL_SUFFIXES = [
    "pharmaceuticals ltd", "pharmaceuticals", "pharma gmbh", "pharma", "api sciences",
    "fine chemicals", "biologics inc", "biologics", "chemie ag", "labs pvt ltd", "labs",
    "ingredients co", "ingredients", "gmbh", "ag", "inc", "ltd", "llc", "co", "corp", "plc",
    "pvt", "limited",
]
_LEGAL_RE = re.compile(r"\b(" + "|".join(re.escape(s) for s in _LEGAL_SUFFIXES) + r")\b")


def normalize_org(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)          # collapse punctuation
    s = _LEGAL_RE.sub(" ", s)               # strip legal suffixes
    s = re.sub(r"\s+", " ", s).strip()
    return s


def org_threshold(a: str, b: str) -> float:
    """Fuzzy threshold SCALED BY LENGTH — short strings need to be nearly exact (one edit is a
    large fraction of the string); long names tolerate more absolute drift."""
    n = min(len(a), len(b))
    if n <= 6:
        return 0.92
    if n <= 12:
        return 0.86
    return 0.80


# ---- Class 4: person names — parse into components, match component-wise --------------------
# Included for completeness; this domain has almost no person entities (suppliers are orgs),
# which is a deliberate scenario choice — it sidesteps the hardest resolution class for free.
def parse_person(s: str) -> dict:
    parts = s.strip().split()
    return {"given": parts[0] if parts else "", "family": parts[-1] if len(parts) > 1 else ""}
