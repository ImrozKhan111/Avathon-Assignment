"""Typed entity extraction from document text, and the cache that makes it affordable.

Entities only — no relations. An edge is a separate claim with its own corroboration and its
own failure modes, and nothing downstream queries one: what the document executor needs is
"which passages are about this firm".

What extraction replaces is dictionary lookup, which could only find names it already had:
it missed every company absent from the table — 14 of 20 documents are filed by one — and,
having no notion of TYPE, had to guess from capitalisation ratios whether "China" was a
company. A type label settles that in one field.

These tests use a fake model, because what needs pinning is the machinery around the call:
that a cached chunk is never re-sent, that a prompt change invalidates the cache, that an
unknown type is recorded rather than dropped, and that a bad response is not cached.
"""
import json

import pytest

from triage.build import ontology
from triage.build.extract import (Cache, Extraction, Extractor, PROMPT_VERSION, cache_key,
                            split_known)


def _resp(entities=(), types=()):
    return {"entities": [{"text": t, "type": ty, "evidence": ev, "confidence": c}
                         for t, ty, ev, c in entities],
            "proposed_types": list(types)}


class _FakeLLM:
    model = "fake-model"

    def __init__(self, response=None, raises=None):
        self.response = response if response is not None else _resp()
        self.raises = raises
        self.calls = 0

    def json(self, system, user, schema, effort=None):
        self.calls += 1
        if self.raises:
            raise self.raises
        return self.response


@pytest.fixture()
def cache(tmp_path):
    return Cache(path=str(tmp_path / "extractions.json"))


# ---------------------------------------------------------------- the cache
def test_an_unchanged_chunk_is_never_re_sent(cache):
    """The property that makes this affordable: adding ten documents costs ten calls, not
    1,240. Without it every re-ingest re-reads the whole corpus."""
    llm = _FakeLLM(_resp([("Pfizer", "ORG", "Pfizer Inc shall supply", "high")]))
    ex = Extractor(llm, cache)
    chunks = [("c1", "Pfizer Inc shall supply", "supply_agreement")]
    ex.run(chunks)
    ex.run(chunks)
    assert llm.calls == 1
    assert ex.stats["cached"] == 1


def test_the_cache_survives_a_new_process(cache, tmp_path):
    llm = _FakeLLM()
    Extractor(llm, cache).run([("c1", "text", "")])
    reopened = Extractor(_FakeLLM(), Cache(path=cache.path))
    reopened.run([("c1", "text", "")])
    assert reopened.stats["cached"] == 1


def test_changed_text_is_a_cache_miss(cache):
    llm = _FakeLLM()
    ex = Extractor(llm, cache)
    ex.run([("c1", "one", "")])
    ex.run([("c1", "two", "")])
    assert llm.calls == 2


def test_a_prompt_change_invalidates_everything():
    """Correct, and the right price. A cache keyed only on text would keep serving results
    produced by instructions that no longer exist."""
    a = cache_key("same text", "m")
    import triage.build.extract as m
    original = m.PROMPT_VERSION
    try:
        m.PROMPT_VERSION = original + "-changed"
        assert cache_key("same text", "m") != a
    finally:
        m.PROMPT_VERSION = original


def test_the_model_is_part_of_the_key():
    assert cache_key("t", "haiku") != cache_key("t", "opus")


def test_a_failed_call_is_not_cached(cache):
    """Otherwise a transient outage is remembered as an empty result forever."""
    ex = Extractor(_FakeLLM(raises=RuntimeError("down")), cache)
    ex.run([("c1", "text", "")])
    assert ex.stats["failed"] == 1
    assert cache.data == {}


def test_a_malformed_response_is_not_cached(cache):
    ex = Extractor(_FakeLLM({"entities": "not a list"}), cache)
    ex.run([("c1", "text", "")])
    assert cache.data == {}


# ---------------------------------------------------------------- the vocabulary
def test_the_prompt_carries_the_generated_vocabulary():
    """Adding a type to `ontology.py` changes the prompt on the next call, with nothing else
    to edit — the same derived-not-declared rule the rest of the system follows."""
    from triage.core import prompts
    text = prompts.system("extractor", vocabulary=ontology.describe())
    for t in ontology.type_names():
        assert t in text
    assert "DURATION" in text


def test_properties_are_declared_as_not_entities():
    """A cure period is a duration and the most useful thing in a supply agreement, and it is
    still a property of the obligation, not a thing with an identity."""
    text = ontology.describe()
    assert "PROPERTIES, not entities" in text
    for p in ontology.PROPERTY_TYPES:
        assert p in text


def test_types_without_master_data_say_so():
    """So the extractor is not led to expect a link that cannot exist."""
    text = ontology.describe()
    assert "no master data" in text


def test_only_types_with_an_identifier_are_linkable():
    assert set(ontology.linkable_types()) == {"ORG", "PRODUCT"}


# ---------------------------------------------------------------- open world
def test_an_unknown_type_is_recorded_not_dropped(cache):
    """An unknown type is a finding. Forcing it into an existing box is how a closed
    vocabulary stays wrong without anyone noticing."""
    ex = Extractor(_FakeLLM(_resp([("Acme", "SUPPLIER_TIER", "e", "low")])), cache)
    results = ex.run([("c1", "t", "")])
    inside, outside = split_known(results)
    assert not inside
    assert outside and outside[0][1].type == "SUPPLIER_TIER"


def test_proposals_are_counted_across_chunks(tmp_path):
    """One proposal is a model being creative about one passage; twenty is a gap."""
    props = ontology.Proposals()
    for _ in range(ontology.PROMOTE_AFTER):
        props.propose("SUPPLIER_TIER")
    props.propose("ONE_OFF")
    pending = dict(props.pending())
    assert "SUPPLIER_TIER" in pending and "ONE_OFF" not in pending


def test_an_approved_type_leaves_the_queue():
    props = ontology.Proposals()
    for _ in range(ontology.PROMOTE_AFTER):
        props.propose("SUPPLIER_TIER")
    assert props.pending()
    props.approve("SUPPLIER_TIER")
    assert not props.pending()


def test_proposals_round_trip_through_disk(tmp_path):
    path = str(tmp_path / "ontology.json")
    props = ontology.Proposals()
    props.propose("SUPPLIER_TIER", 7)
    props.save(path)
    assert ontology.Proposals.load(path).node["SUPPLIER_TIER"] == 7


def test_a_missing_ontology_file_is_an_empty_queue_not_a_crash(tmp_path):
    assert ontology.Proposals.load(str(tmp_path / "nope.json")).node == {}
