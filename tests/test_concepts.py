"""Concept discovery — which columns hold the same kind of thing, measured not declared.

This is level one of entity linking, and the reason it is derived rather than written down is
the same reason the executor boundary is: a hand-written map of "these columns hold firms"
drifts, and drifts silently. Here it is recomputed from the values every time.
"""
import pytest

from triage import catalog
from triage.concepts import (Family, Member, confidence, discover, grounding_targets,
                             is_entity, jaccard, master_table, name_similarity)


# ---------------------------------------------------------------- the measure
def test_confidence_lets_values_lead_and_names_arbitrate():
    """Two columns full of integers overlap by coincidence; two columns called `firm_id`
    almost never do so innocently. Hence 0.65/0.35 rather than either alone."""
    assert confidence(1.0, 0.0) > confidence(0.0, 1.0)
    assert confidence(1.0, 1.0) == 1.0
    assert confidence(0.0, 0.0) == 0.0


def test_name_similarity_is_stemmed():
    """`firm` and `firms` are the same word; unstemmed, `recalling_firm` and `firm_id` share
    nothing."""
    assert name_similarity("firm_id", "firms_id") == 1.0
    assert name_similarity("recalling_firm", "firm") > 0


def test_jaccard_handles_the_empty_case():
    assert jaccard(set(), set()) == 0.0
    assert jaccard({"a"}, {"a"}) == 1.0


# ---------------------------------------------------------------- discovery
def test_the_firm_family_is_discovered(con):
    """`firms.firm_id` and `recalls.firm_id` hold the same values. Nobody said so."""
    fams = {f.name: f for f in discover(con)}
    fam = fams.get("firms.firm_id")
    assert fam is not None
    members = {f"{m.table}.{m.column}" for m in fam.accepted()}
    assert "recalls.firm_id" in members


def test_the_raw_and_resolved_firm_columns_are_found_to_be_the_same_concept(con):
    """`recalls.recalling_firm` is the text a feed published and `firms.name` is what it
    resolved to. The system already had to be told this by hand once, for the SQL agent;
    value overlap finds it without being told."""
    fams = {f.name: f for f in discover(con)}
    fam = fams.get("recalls.recalling_firm")
    assert fam is not None
    assert any(m.table == "firms" and m.column == "name" for m in fam.accepted())


def test_the_canonical_column_is_the_one_with_more_values(con):
    """The table that DEFINES an entity holds every one of them; a table that references it
    holds a subset. That is a property of the data, not a convention."""
    fams = {f.name: f for f in discover(con)}
    assert "firms.firm_id" in fams          # 1,440 firms
    assert "recalls.firm_id" not in fams    # only firms that had a recall


def test_weak_overlaps_go_to_a_review_queue_rather_than_the_mapping(con):
    """Enough overlap to notice, not enough to trust, is a third outcome — not silently
    accepted and not silently dropped."""
    pending = [(f.name, m) for f in discover(con) for m in f.pending()]
    assert pending, "expected at least one borderline pair worth a human glance"
    for _name, m in pending:
        assert m.confidence < 0.45


# ---------------------------------------------------------------- grounding
def test_a_firm_name_grounds_to_the_firm_id_not_to_a_neighbouring_id(con):
    """The bug a first attempt made: it grounded `recalls.recalling_firm` to
    `recalls.recall_number`, because that id sat in the same table. A recall number
    identifies a recall, not a company."""
    targets = grounding_targets(con)
    assert targets.get("recalls.recalling_firm") == "firms.firm_id"
    assert targets.get("firms.name") == "firms.firm_id"


def test_the_master_table_is_found_by_uniqueness_not_by_name(con):
    """`firms.name` is 1,440 distinct across 1,440 rows; `recalls.recalling_firm` is the same
    values across 17,897 rows. Only one of them defines the entity."""
    fam = next(f for f in discover(con) if f.name == "recalls.recalling_firm")
    assert master_table(con, fam) == "firms"


def test_a_category_grounds_to_nothing(con):
    """`dosage_form` is 32 values across 341 products — an attribute of a product, not a
    product. Grounding "Injection" to an NDC is not a weak link, it is a wrong one."""
    targets = grounding_targets(con)
    assert "products.dosage_form" not in targets
    assert "products.marketing_category" not in targets


def test_entity_and_category_are_separated_by_measured_cardinality(con):
    fams = {f.name: f for f in discover(con)}
    assert is_entity(con, fams["firms.name"], "firms")
    assert not is_entity(con, fams["products.dosage_form"], "products")


def test_every_grounding_target_is_a_real_column(con):
    for _fam, target in grounding_targets(con).items():
        table, column = target.split(".")
        assert column in catalog.TABLES[table], target
