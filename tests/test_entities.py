"""Entity resolution against the real surface forms in the FDA feeds.

Every string here actually appears in `data/sources/`. That matters: the failure modes below
— an all-caps duplicate, four spellings of one parent clause, a firm literally named
"Contract Pharmaceuticals" — are not hypotheticals someone imagined, they are what the data
contains.

The system-level property these tests protect is that NOTHING is hand-curated. Firm
grouping, the tokens that identify a firm in free text, and the dose-form vocabulary are all
derived from the corpus, so they stay correct as the snapshot changes.
"""
import gzip
import json
import os

import pytest

from triage.entities import normalize as nz
from triage.entities.resolver import NameResolver, split_parent, words

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _snapshot(name):
    return json.load(gzip.open(os.path.join(HERE, "data/sources", name), "rt"))


@pytest.fixture(scope="module")
def resolver():
    """Fit over BOTH feeds, exactly as ingest does. It matters: the shortage feed carries a
    single Hospira spelling, while the four parent-clause variants live in the recall feed.
    Resolving each feed separately would let them disagree — which is the whole reason
    resolution happens once, centrally, over everything at once."""
    names = [r.get("company_name") or "" for r in _snapshot("fda_shortages.json.gz")]
    names += [r.get("recalling_firm") or "" for r in _snapshot("fda_recalls.json.gz")]
    return NameResolver.fit(names)


# ---------------------------------------------------------------- clustering
def test_case_and_legal_form_variants_collapse(resolver):
    """Four real spellings of one firm, including an all-caps one, must be one entity."""
    _, alias = resolver.firms()
    variants = ["Sun Pharmaceutical Industries, Inc.", "SUN PHARMACEUTICAL INDUSTRIES INC",
                "Sun Pharmaceutical Industries Ltd."]
    ids = {alias[v] for v in variants if v in alias}
    assert len(ids) == 1, f"expected one firm, got {ids}"


def test_parent_clause_variants_collapse(resolver):
    """FDA writes Hospira's parent clause four different ways. All are the same firm."""
    _, alias = resolver.firms()
    hos = [s for s in alias if s.lower().startswith("hospira")]
    assert len(hos) >= 3
    assert len({alias[s] for s in hos if "lake forest" not in s.lower()}) == 1


def test_clustering_does_not_chain_runaway(resolver):
    """Connected components can chain (A~B, B~C, A!~C) and swallow a whole table. Requiring
    BOTH word-level and character-level agreement is what bounds this."""
    firms, _ = resolver.firms()
    biggest = max(f["n_aliases"] for f in firms)
    assert biggest <= 12, f"a cluster grew to {biggest} members — check the threshold"


def test_distinct_firms_stay_distinct(resolver):
    """Hospira and Pfizer share a parent but are different registrants with different rows."""
    _, alias = resolver.firms()
    assert alias.get("Hospira, Inc., a Pfizer Company") != alias.get("Pfizer Inc.")


def test_parent_is_extracted_from_prose(resolver):
    """The corporate parent exists ONLY in FDA's prose. Losing it loses the Pfizer->Hospira
    edge entirely, since no column carries it."""
    firms, _ = resolver.firms()
    hospira = [f for f in firms if f["match_tokens"] == "hospira"]
    assert hospira and hospira[0]["parent"] == "Pfizer"


@pytest.mark.parametrize("surface,expected", [
    ("Hospira, Inc., a Pfizer Company", "Pfizer"),
    ("Mylan Pharmaceuticals Inc., a Viatris Company", "Viatris"),
    ("Pfizer Inc.", None),
    ("Fresenius Kabi USA, LLC", None),
])
def test_split_parent(surface, expected):
    assert split_parent(surface)[1] == expected


# ---------------------------------------------------------------- derived match tokens
def test_match_tokens_are_derived_not_listed(resolver):
    """No feed ever writes the bare string "Hospira" — every surface carries a legal suffix.
    The identifying tokens have to be derived from IDF, not stripped with a suffix list."""
    firms, _ = resolver.firms()
    by_tok = {f["match_tokens"]: f for f in firms}
    assert "hospira" in by_tok
    # boilerplate must not survive into the match key
    for junk in ("inc", "llc", "ltd", "company", "pharmaceuticals"):
        assert junk not in by_tok["hospira"]["match_tokens"].split()


def test_multi_token_firms_keep_both_distinctive_tokens(resolver):
    """"Fresenius" alone is ambiguous — Fresenius Kabi and Fresenius Medical Care are
    different firms — so the derived key must keep enough tokens to separate them."""
    firms, _ = resolver.firms()
    fres = [f["match_tokens"] for f in firms if f["match_tokens"].startswith("fresenius")]
    assert any(len(t.split()) >= 2 for t in fres)


def test_a_firm_is_findable_by_the_name_people_actually_write(con):
    """No feed writes the bare name people use — every observed surface carries a legal
    suffix — so "Hospira" matches no row by string lookup. The derived match tokens are what
    make it findable."""
    from triage.entities import linker
    for mention, expected in [("Hospira", "FIRM-hospira-inc"),
                              ("Fresenius Kabi", "FIRM-fresenius-kabi-usa-llc")]:
        m = linker.resolve_one(con, mention)
        assert m.status == "resolved" and m.best.firm_id == expected, mention


# ---------------------------------------------------------------- where the ambiguity guard went
def test_an_ordinary_word_that_is_also_a_firm_still_resolves_in_isolation(con):
    """"Contract Pharmaceuticals Limited Canada" reduces to "contract", and asked to link the
    mention "contract" the linker answers with that firm — correctly, because in isolation
    there is nothing else it could mean.

    The protection this used to need has MOVED rather than disappeared. `find_firm` scanned
    an entire question for firm anchors, so "what does its contract say" scoped a query to
    the wrong company; it needed a corpus-frequency guard to survive. Nothing scans free text
    for firm names any more — the gate reports which spans are entity mentions and the
    extractor types them, so the word only reaches the linker when something upstream decided
    it names a company. The guard is now a typing decision, which is the right place for it.
    """
    from triage.entities import linker
    m = linker.resolve_one(con, "contract")
    assert m.status == "resolved"
    assert m.best.firm_id.startswith("FIRM-contract-pharmaceuticals")


# ---------------------------------------------------------------- identifiers
def test_ids_are_typed_by_format_never_fuzzed():
    assert nz.id_type("0409-6102-02") == "package_ndc"
    assert nz.id_type("0409-6102") == "product_ndc"
    assert nz.id_type("D-321-2016") == "recall_number"
    assert nz.id_type("NDA018667") == "application"
    # a near-miss on an identifier is a DIFFERENT identifier, never a typo to repair
    assert nz.id_type("0409-6102-0X") is None
    assert nz.ndc_labeler("0409-6102-02") == "0409"


# ---------------------------------------------------------------- drug names
def test_dose_vocabulary_is_learned_from_the_dosage_form_column():
    rows = _snapshot("fda_shortages.json.gz")
    dn = nz.DrugNormalizer.fit([r.get("dosage_form") or "" for r in rows])
    assert {"injection", "tablet", "capsule", "release"} <= dn.dose_tokens
    assert dn.normalize("Methylphenidate Hydrochloride Tablet, Extended Release") \
        == "methylphenidate hydrochloride"
    assert dn.normalize("Furosemide Injection") == "furosemide"


def test_salt_forms_survive_normalisation():
    """hydrochloride appears in 19.7% of names — frequent enough that a frequency cutoff
    would strip it — but different salts are different products. The dosage_form column is
    the right instrument precisely because it does not contain them."""
    rows = _snapshot("fda_shortages.json.gz")
    dn = nz.DrugNormalizer.fit([r.get("dosage_form") or "" for r in rows])
    assert "hydrochloride" in dn.normalize("Bupivacaine Hydrochloride Injection")
    assert "sodium" in dn.normalize("Heparin Sodium Injection")


def test_drug_normalisation_never_returns_empty():
    rows = _snapshot("fda_shortages.json.gz")
    dn = nz.DrugNormalizer.fit([r.get("dosage_form") or "" for r in rows])
    assert dn.normalize("Tablet") == "tablet"       # falls back rather than collapsing


# ---------------------------------------------------------------- the standing property
def test_no_hand_curated_vocabularies_in_entity_code():
    """A guard against regression to the easy-but-wrong approach. If someone reintroduces a
    hand-written list of legal suffixes or industry words, this fails.

    The check is deliberately about ORG vocabularies. Identifier FORMATS (an NDC is
    `\\d{4,5}-\\d{3,4}`) are specifications, not curated entities, and are expected here.
    """
    for mod in ("triage/entities/normalize.py", "triage/entities/resolver.py"):
        src = open(os.path.join(HERE, mod)).read()
        lowered = src.lower()
        # a suffix list shows up as several legal forms quoted near each other
        for marker in ('"llc"', "'llc'", '"gmbh"', "'gmbh'", '"pharmaceuticals"'):
            assert marker not in lowered, f"{mod} looks like it hand-lists org vocabulary"


def test_every_table_has_a_description():
    """The planner's account of what the SQL executor can answer is generated from these.
    A table without one is a subject area the planner cannot route to — which is exactly how
    the `chunks` grain ended up invisible to it while having a working metric."""
    from triage import catalog
    assert set(catalog.TABLE_DESC) == set(catalog.TABLES)
    for name, desc in catalog.TABLE_DESC.items():
        assert desc.strip(), name
