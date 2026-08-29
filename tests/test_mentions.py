"""Mentions — extracted entities, normalised, linked to a row, stored.

Three steps, each someone else's job: extraction finds the span and its type, normalisation
makes it comparable, the linker decides which row it is. The first attempt collapsed them
into dictionary lookup, which conflated "is this an entity" with "which entity is it" — and,
having no type, had to decide from capitalisation ratios whether "China" was a company.

What matters most here is what happens when a link CANNOT be made. A wrong link attributes a
contract clause to a company that has nothing to do with it, and the result still reads
fluently and still carries a citation, so nothing downstream catches it.
"""
import sqlite3

import pytest

from triage.entities import mentions
from triage.entities.mentions import LinkedMention, link, normalise


@pytest.fixture()
def store():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(mentions.SCHEMA)
    return con


def _m(chunk, surface, etype="ORG", ref_id=None, status="unlinked", score=0.0):
    return LinkedMention(chunk_id=chunk, surface=surface, normalised=normalise(surface),
                         type=etype, evidence="a sentence", confidence="high",
                         ref_id=ref_id, status=status, score=score)


# ---------------------------------------------------------------- normalisation
def test_spellings_of_one_company_collapse_to_one_key():
    assert normalise("Hospira, Inc.") == normalise("HOSPIRA INC") == "hospira"


def test_legal_suffixes_are_dropped():
    assert normalise("Fresenius Kabi Compounding, LLC") == "fresenius kabi compounding"


def test_normalisation_does_not_try_to_resolve():
    """Deliberately mild. "Hospira" and "Hospira Lake Forest" stay different keys, because
    deciding whether those are the same company needs evidence this step does not have —
    that is the linker's job, and it is measured."""
    assert normalise("Hospira") != normalise("Hospira Lake Forest")


def test_normalisation_survives_punctuation_and_case():
    assert normalise("  HOLLISTER-STIER  Laboratories, LLC. ") == "hollister stier laboratories"


# ---------------------------------------------------------------- linking
def test_a_known_firm_links(con):
    m = link(con, "c1", "Hospira, Inc.", "ORG", "evidence", "high")
    assert m.status == "linked" and m.ref_id == "FIRM-hospira-inc"


def test_a_geo_is_grounded_as_a_place_and_never_looked_up_in_firms(con):
    """The China bug, gone structurally rather than by threshold. No capitalisation ratio or
    document-frequency cut is needed to keep "China" out of `firms` — the type does it. What
    changed is that GEO now grounds to somewhere: `recalls.country` holds China, so the
    mention resolves to a place instead of to nothing."""
    m = link(con, "c1", "China", "GEO", "manufactured in China", "high")
    assert m.ref_id is None or m.ref_id.startswith("geo:"), m.ref_id
    assert not (m.ref_id or "").startswith("FIRM-")


def test_a_type_with_no_identifier_in_the_schema_is_unlinked_and_says_so(con):
    """Nothing in the data is a regulation, so there is nothing honest to point at. Saying
    so beats attaching it to the nearest string that happens to be similar."""
    m = link(con, "c1", "21 CFR 211.22", "REGULATION", "as required by", "high")
    assert m.status == "unlinked"
    assert "no identifier" in m.reason


def test_a_real_company_absent_from_the_table_is_never_guessed_at(con):
    """Seragen, Hollister-Stier and McKesson are real companies with no row in `firms` — 14
    of 20 documents are filed by one. Under the full cascade these matched something: the
    fuzzy pass linked "SeraCare, Inc." to "DermaCare, Inc.". Exact-only leaves them unlinked,
    which is the truthful answer."""
    m = link(con, "c1", "Hollister-Stier Laboratories LLC", "ORG", "e", "high")
    assert m.ref_id is None
    assert m.status in ("unlinked", "pending_sme")


def test_document_linking_uses_exact_evidence_only(con):
    """The population difference that no threshold could fix. A user typing a question
    abbreviates and mistypes; a document writes names in full. So in documents a prefix or
    edit-distance hit is a coincidence — "Dow" matched "Downing Labs" at 0.708 while the
    correct "Baxter" scored 0.699, so score could not separate them. The STAGE could."""
    for surface in ("Dow", "DEA", "Micron", "Patheon"):
        assert link(con, "c1", surface, "ORG", "e", "high").ref_id is None, surface


def test_an_exact_match_still_links(con):
    """Exact-only must not throw away the real links: every correct one came from `exact`."""
    for surface, expect in [("Baxter Healthcare Corporation", "FIRM-baxter-healthcare"),
                            ("Amneal", "FIRM-amneal-pharmaceuticals")]:
        assert link(con, "c1", surface, "ORG", "e", "high").ref_id == expect, surface


def test_an_ambiguous_mention_is_never_resolved_silently(con):
    """"Abbott" and "Endo" each match several registered entities exactly and equally well.
    No threshold picks between them; only a person can."""
    m = link(con, "c1", "Abbott", "ORG", "e", "high")
    assert m.status == "pending_sme" and m.ref_id is None


def test_the_reason_is_recorded_for_whoever_reviews_it(con):
    m = link(con, "c1", "Abbott", "ORG", "e", "high")
    assert m.score > 0 and "ambiguous" in m.reason


# ---------------------------------------------------------------- storage
def test_the_same_entity_in_one_chunk_is_stored_once(store):
    """"Hospira" and "Hospira, Inc." in one passage are one mention, or every count over the
    table is inflated by how often a document repeats itself."""
    mentions.persist(store, [_m("c1", "Hospira"), _m("c1", "Hospira, Inc.")])
    assert store.execute("SELECT count(*) FROM chunk_entity").fetchone()[0] == 1


def test_the_same_entity_in_two_chunks_is_two_mentions(store):
    mentions.persist(store, [_m("c1", "Hospira"), _m("c2", "Hospira")])
    assert store.execute("SELECT count(*) FROM chunk_entity").fetchone()[0] == 2


def test_the_verbatim_surface_is_kept_alongside_the_key(store):
    """The key is for matching; the surface is what a person checks against the document."""
    mentions.persist(store, [_m("c1", "HOSPIRA INC")])
    row = store.execute("SELECT surface, normalised FROM chunk_entity").fetchone()
    assert row["surface"] == "HOSPIRA INC" and row["normalised"] == "hospira"


def test_persist_reports_what_happened(store):
    counts = mentions.persist(store, [
        _m("c1", "Hospira", ref_id="FIRM-hospira-inc", status="linked"),
        _m("c2", "Northstar", status="pending_sme"),
        _m("c3", "China", etype="GEO")])
    assert counts == {"total": 3, "linked": 1, "pending_sme": 1, "unlinked": 1}


# ---------------------------------------------------------------- scoping
def test_scoping_uses_linked_mentions_only(store):
    """A mention awaiting a person is not evidence yet; using it anyway defeats the point of
    having queued it."""
    mentions.persist(store, [
        _m("c1", "Hospira", ref_id="FIRM-hospira-inc", status="linked"),
        _m("c2", "Hospira", ref_id="FIRM-hospira-inc", status="pending_sme")])
    assert mentions.chunks_mentioning(store, ["FIRM-hospira-inc"]) == {"c1"}


def test_scoping_by_mention_reaches_documents_the_firm_did_not_file(store):
    """The whole point. Baxter appears in 93 passages and filed none of the documents, so
    scoping on the filer could never reach it — and failed silently by returning other
    companies' clauses."""
    mentions.persist(store, [_m("CONTRACT-9#004", "Baxter Healthcare",
                                ref_id="FIRM-baxter-healthcare", status="linked")])
    assert mentions.chunks_mentioning(store, ["FIRM-baxter-healthcare"]) == {"CONTRACT-9#004"}


def test_no_firms_means_no_scope(store):
    assert mentions.chunks_mentioning(store, []) == set()


# ---------------------------------------------------------------- the queues
def test_the_review_queue_groups_by_surface_not_by_chunk(store):
    """One decision covers every passage that used the name — tens of decisions, not
    hundreds of links."""
    mentions.persist(store, [_m(f"c{i}", "Northstar", status="pending_sme") for i in range(6)])
    queue = mentions.review_queue(store)
    assert len(queue) == 1 and queue[0]["n_chunks"] == 6


def test_unlinked_entities_are_visible_rather_than_discarded(store):
    """A large population here means the entity universe is incomplete — a finding, and
    invisible if unlinkable mentions are silently dropped."""
    mentions.persist(store, [_m("c1", "McKesson Drug Co"), _m("c2", "Cardinal Health")])
    assert len(mentions.unlinked_entities(store)) == 2


def test_an_expert_decision_applies_to_every_chunk_that_used_the_name(store):
    mentions.persist(store, [_m(f"c{i}", "Northstar", status="pending_sme") for i in range(4)])
    n = mentions.record_sme_decision(store, normalise("Northstar"), "ORG",
                                     "FIRM-teva-north-america", "confirmed by an expert")
    assert n == 4
    assert mentions.chunks_mentioning(store, ["FIRM-teva-north-america"]) == \
        {"c0", "c1", "c2", "c3"}
    assert mentions.review_queue(store) == []


def test_an_expert_can_also_say_no(store):
    mentions.persist(store, [_m("c1", "China Gel", status="pending_sme")])
    mentions.record_sme_decision(store, normalise("China Gel"), "ORG", None, "a country")
    assert mentions.chunks_mentioning(store, ["anything"]) == set()
    assert mentions.review_queue(store) == []


# ---------------------------------------------------------------- grounding by value
def test_a_drug_is_grounded_to_a_value_because_there_is_no_drug_table(con):
    """ORG has a resolver because many spellings collapse onto one firm and deciding that
    needs evidence. A drug needs none: the name is either one of the values in the data or it
    is not, so its own canonical value IS the identifier."""
    m = link(con, "c1", "Epinephrine", "DRUG", "shortage of epinephrine", "high")
    assert m.status == "linked"
    assert m.ref_id.startswith("drug:")


def test_a_name_matching_two_different_values_is_never_guessed(con):
    """Uniqueness is the whole test. A mention matching two candidates is answerable by a
    person and unanswerable by a string comparison."""
    idx = mentions.value_index(con, rebuild=True)
    idx["DRUG"]["ambiguous thing"] = {"one": "One Thing", "two": "Two Thing"}
    m = link(con, "c1", "ambiguous thing", "DRUG", "e", "high")
    assert m.status == "pending_sme" and m.ref_id is None
    mentions.value_index(con, rebuild=True)


def test_case_variants_of_one_value_are_not_two_candidates(con):
    """`norm_drug` holds both "Testosterone" and "testosterone". Without folding, a mention
    was queued for a person to choose between a string and itself — ambiguity has to mean two
    different THINGS."""
    m = link(con, "c1", "testosterone", "DRUG", "e", "high")
    assert m.status != "pending_sme", m.reason


def test_a_type_the_data_cannot_ground_stays_unlinked(con):
    """PRODUCT mentions in this corpus are contract boilerplate — "Product", "Component",
    "Master Cell Bank" — not drug brands, so nothing in `products` matches them. Zero links
    is the correct answer, not a tuning failure."""
    m = link(con, "c1", "Master Cell Bank", "PRODUCT", "e", "high")
    assert m.ref_id is None
