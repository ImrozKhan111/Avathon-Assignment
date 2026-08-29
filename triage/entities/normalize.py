"""Type-dispatched normalisation. A single strategy across all entity types is the actual
mistake — a near-miss on an organisation name is a spelling variant; a near-miss on an NDC
code is a DIFFERENT product.

Nothing in this module is a hand-curated word list. The two things that look like
vocabularies are not:

  * ID_PATTERNS are FORMAT SPECIFICATIONS published by FDA (an NDC is
    labeler-product-package; a recall number is `D-321-2016`). They describe a syntax, not a
    set of known entities, so they neither go stale nor encode anyone's judgement about
    which entities matter.
  * DrugNormalizer LEARNS its dose-form vocabulary from the data's own `dosage_form`
    column. openFDA already separates dose form from molecule, so the words to strip are
    stated by the feed rather than guessed by us — 26 tokens, discovered not written.

Organisation resolution lives in `resolver.py` and is likewise fully derived (IDF over the
observed names). See that module for why hand-listing legal suffixes is the wrong instrument.
"""
from __future__ import annotations
import re

# ---- Class 1: structured identifiers — regex recognition, NEVER fuzzy ----------------------
# Format specifications, not curated entities. A one-character difference in an identifier
# means a different thing, so these are matched exactly and never repaired.
ID_PATTERNS = {
    "package_ndc": re.compile(r"\d{4,5}-\d{3,4}-\d{1,2}"),
    "product_ndc": re.compile(r"\d{4,5}-\d{3,4}"),
    "recall_number": re.compile(r"[DFVBN]-\d{3,4}-\d{4}"),
    "application": re.compile(r"(?:NDA|ANDA|BLA)\d{6}"),
    "cfr": re.compile(r"21 CFR \d+\.\d+(?:\([a-z0-9]\))*"),
}
_ANY_ID = re.compile(
    r"\b(?:\d{4,5}-\d{3,4}(?:-\d{1,2})?|[DFVBN]-\d{3,4}-\d{4}|(?:NDA|ANDA|BLA)\d{6})\b")


def looks_like_id(s: str) -> bool:
    return bool(_ANY_ID.fullmatch(s.strip()))


def id_type(s: str) -> str | None:
    """Most specific first: a package NDC also matches the product NDC prefix pattern."""
    s = s.strip()
    for t in ("package_ndc", "product_ndc", "recall_number", "application", "cfr"):
        if ID_PATTERNS[t].fullmatch(s):
            return t
    return None


def ndc_labeler(ndc: str) -> str | None:
    """The labeler segment of an NDC — the join key from a product back to whoever markets
    it. Structural, defined by the identifier's format."""
    m = re.match(r"^(\d{4,5})-", ndc.strip())
    return m.group(1) if m else None


def simple_norm(s: str) -> str:
    """Casefold and collapse punctuation/whitespace. No word removal — that requires
    knowing which words are uninformative, which is a corpus property, not a constant."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


# ---- Class 2: drug names — dose form learned from the feed's own column --------------------
class DrugNormalizer:
    """Strips dose-form words from a drug name so the same molecule is one entity.

    'Methylphenidate Hydrochloride Tablet, Extended Release' and 'Methylphenidate
    Hydrochloride Injection' are the same molecule in two presentations. Dose form already
    has its own column, so leaving it inside the name would split one drug into several.

    The vocabulary is read straight from the feed's own `dosage_form` values — 26 tokens in
    this corpus (injection, tablet, capsule, extended, release, ophthalmic, ...). That makes
    it authoritative rather than guessed, and it needs no threshold: FDA has already
    declared which words are dose forms by putting them in that column.

    Salt forms (hydrochloride 19.7% of names, sodium 7.1%, sulfate 4.6%) deliberately
    SURVIVE. They are frequent enough that a frequency cutoff would strip them, but they
    distinguish genuinely different products, so frequency is the wrong instrument here —
    the column is the right one.

    An earlier attempt inferred extra qualifiers from tokens co-occurring with dose words.
    It failed badly: nearly every generic name contains a dose word, so the co-occurrence
    ratio was ~1.0 for almost everything and the model absorbed the molecules themselves —
    'Bupivacaine Hydrochloride Injection, USP' normalised to 'usp'. Recorded here because
    the failure is not obvious in advance.
    """

    def __init__(self, dose_tokens: frozenset[str]):
        self.dose_tokens = dose_tokens

    @classmethod
    def fit(cls, dosage_forms) -> "DrugNormalizer":
        toks: set[str] = set()
        for v in dosage_forms:
            toks.update(simple_norm(v).split())
        toks.discard("")
        toks.discard("for")            # a preposition inside "Injection, for Solution"
        return cls(frozenset(toks))

    def normalize(self, name: str) -> str:
        ws = simple_norm(name).split()
        kept = [w for w in ws if w not in self.dose_tokens]
        # never return empty: a name made entirely of dose words is better kept whole than
        # collapsed into a bucket shared with every other such name
        return " ".join(kept) if kept else " ".join(ws)


# A module-level default so callers that have not fitted one still behave sensibly; ingest
# replaces it with a fitted instance built from the snapshot.
_DEFAULT = DrugNormalizer(frozenset())


def normalize_drug(name: str, normalizer: DrugNormalizer | None = None) -> str:
    return (normalizer or _DEFAULT).normalize(name)
