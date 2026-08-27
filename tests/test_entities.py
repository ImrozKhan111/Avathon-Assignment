"""Entity linking — labelled mentions stratified by morphology class, including misspelled,
ambiguous, and an id one character off a real one. Aggregate accuracy hides that ids resolve at
100% while fuzzy org names are lower — so the eval reports per-class."""
import pytest

from triage.entities import linker
from triage.entities import normalize as N


# (surface, expected_decision, expected_entity_id_or_None, class)
CASES = [
    # Class 1 — structured ids: exact or refuse, NEVER fuzzy
    ("SUP-0001", "resolve", "SUP-0001", "id"),
    ("MAT-001", "resolve", "MAT-001", "id"),
    ("SUP-9999", "refuse", None, "id"),          # id pattern, no such entity → refuse, not nearest
    ("SUP-O001", "refuse", None, "id"),          # letter-O for zero: a different id, never fuzzed
    # Class 2 — controlled vocab
    ("Germany", "resolve", "DE", "vocab"),
    ("india", "resolve", "IN", "vocab"),
    # Class 3 — organisations: normalise absorbs legal-suffix / case variants
    ("Kraylon Pharmaceuticals Ltd.", "resolve", "SUP-0001", "org"),
    ("Kraylon Pharma", "resolve", "SUP-0001", "org"),
    ("kraylon", "resolve", "SUP-0001", "org"),
    ("Nordis", "resolve", "SUP-0002", "org"),
    ("Definitely Not A Supplier Xyzzy", "refuse", None, "org"),
]


@pytest.mark.parametrize("surface,decision,eid,cls", CASES)
def test_resolution(con, surface, decision, eid, cls):
    r = linker.resolve(surface, con, learn=False)
    assert r["decision"] == decision, f"{surface!r} → {r}"
    if eid is not None:
        assert r["entity_id"] == eid, f"{surface!r} → {r}"


def test_id_near_miss_is_never_fuzzed():
    # the core §04 argument: edit-distance 1 on an id is a DIFFERENT entity, not a typo
    r = linker.resolve("SUP-0009", con=_c())      # exists? depends on data; if not → refuse
    assert r["method"] in ("id_exact", "id_no_match")   # never an org-style fuzzy match
    assert r["decision"] in ("resolve", "refuse")


def test_normalize_org_absorbs_variants():
    assert N.normalize_org("Kraylon Pharmaceuticals Ltd.") == N.normalize_org("Kraylon Pharma")
    assert N.normalize_org("KRAYLON, INC.") == "kraylon"


def test_threshold_scales_with_length():
    # short strings demand near-exact; long names tolerate more drift
    assert N.org_threshold("abc", "abd") > N.org_threshold(
        "a very long organisation name", "a very long organisation nayme")


def _c():
    from triage import db
    return db.connect()
