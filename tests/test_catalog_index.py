"""Retrieval over the semantic layer, for when the catalogue stops fitting in a prompt.

At 69 entries the right answer is to stuff the whole thing: it is ~1.3k cached tokens and it
cannot drop the metric a question needs. These tests pin the behaviour that matters at the
scale where that stops being true — 100 tables and 1,000 columns is ~31k tokens on every
call — and the property that makes slicing safe at all: a slice that misses the metric
produces a REFUSAL downstream, never a wrong number.

The interesting assertion is not "the right metric ranks first". It is that the slice is a
CONNECTED SUBGRAPH. A plan is a metric (which fixes the grain) plus dimensions and filters
reachable from that grain; retrieve ten excellent metrics from six grains and most
combinations in the resulting catalogue are illegal.
"""
import pytest

from triage.core import catalog
from triage.serve.catalog_index import (ALWAYS, _table_of, CatalogueIndex, build_entries, reachable_tables,
                                  render)


@pytest.fixture()
def sliced():
    """An index forced to slice, so the behaviour is testable before the catalogue grows."""
    idx = CatalogueIndex()
    idx.stuff_below = 0
    return idx


# ---------------------------------------------------------------- the entries
def test_every_catalogue_entry_is_addressable():
    entries = build_entries()
    names = {(e.kind, e.name) for e in entries}
    for m in catalog.METRICS:
        assert ("metric", m) in names
    for d in catalog.DIMENSIONS:
        assert ("dimension", d) in names
    for f in catalog.FILTERS:
        assert ("filter", f) in names


def test_entries_are_derived_so_a_new_metric_is_retrievable_immediately():
    """The property the stuffed prompt had, kept: add a metric to `catalog.py` and it is
    reachable from natural language with no index to rebuild by hand. Measurable COLUMNS are
    entries for the same reason and one more — with measures composed at runtime a table can
    have no declared metric at all, and grain selection reads the grain off the best-ranked
    entry that has one."""
    assert len(build_entries()) == (len(catalog.METRICS) + len(catalog.measure_columns())
                                    + len(catalog.DIMENSIONS) + len(catalog.FILTERS))


def test_a_dimension_that_is_a_sql_expression_still_finds_its_table():
    """`posting_year` is `substr(shortages.initial_posting_date, 1, 4)` — the table has to be
    found, not assumed, or expression dimensions fall out of every slice."""
    entry = next(e for e in build_entries() if e.name == "posting_year")
    assert entry.table == "shortages"


# ---------------------------------------------------------------- stuffing vs slicing
def test_a_small_catalogue_is_stuffed_whole():
    """Slicing can drop the answer; stuffing cannot. Below the threshold the cheap path is
    also the safe one, so nothing changes for a catalogue that still fits."""
    sl = CatalogueIndex().select("how many recalls")
    assert sl.stuffed and len(sl.metrics) == len(catalog.METRICS)


def test_slicing_selects_a_single_grain(sliced):
    """The decision a flat top-k never makes. Every metric in the slice aggregates over one
    table, so the combinations offered to the model are all legal."""
    sl = sliced.select("How many Class I recalls are there, by firm?")
    assert sl.grain == "recalls"
    assert {catalog.METRICS[m]["grain"] for m in sl.metrics} == {"recalls"}


def test_the_relevant_metric_survives_the_slice(sliced):
    sl = sliced.select("What fraction of shortage records have a reason published by FDA?")
    assert "reason_given_rate" in sl.metrics
    assert sl.grain == "shortages"


def test_the_slice_is_a_connected_subgraph(sliced):
    """Every dimension and filter offered must be reachable from the grain over the FK edges
    the compiler actually walks — otherwise the model is handed columns it cannot join to."""
    sl = sliced.select("Which firms have the most drug shortages?")
    reachable = reachable_tables(sl.grain)
    # `_table_of` rather than splitting on a dot: a dimension may be an EXPRESSION, and
    # `substr(shortages.initial_posting_date, 1, 4)`.split(".")[0] is "substr(shortages",
    # which is in no schema. The dimension half of this test also used to end in `or True`,
    # so it asserted nothing at all.
    for name in list(sl.dimensions) + list(sl.filters):
        col = catalog.DIMENSIONS.get(name) or catalog.FILTERS[name]
        table = _table_of(col)
        assert table in reachable, f"{name} lives on {table}, unreachable from {sl.grain}"


def test_firm_id_is_pinned_into_every_slice(sliced):
    """Not a convenience. The linker hands the SQL agent a `firm_id` and
    `check_resolved_entity_used` REQUIRES a filter on it — a slice without `firm_id` makes a
    correct plan impossible to express, so the check would reject every attempt."""
    for q in ("how many products are listed", "average days a recall stays open",
              "how many documents are there"):
        sl = sliced.select(q)
        assert ALWAYS["filters"] <= set(sl.filters), q


def test_an_unmatchable_question_falls_back_to_the_whole_catalogue(sliced):
    """Better broad than empty: an empty slice guarantees a refusal, while a broad one only
    costs tokens."""
    assert sliced.select("zzzz qqqq wwww").stuffed


# ---------------------------------------------------------------- graph closure
def test_reachability_follows_the_declared_foreign_keys():
    assert "firms" in reachable_tables("shortages")
    assert "chunks" in reachable_tables("documents")


def test_reachability_is_bounded():
    """A dimension four joins from the grain is not one anybody asked for, and unbounded
    closure returns the whole schema at scale — which is the thing slicing exists to avoid."""
    assert reachable_tables("chunks", max_hops=1) == {"chunks", "documents"}


# ---------------------------------------------------------------- rendering
def test_a_sliced_prompt_carries_its_join_edges(sliced):
    """The model does not write joins, but it must know which tables are connected or it
    cannot tell a legal dimension from an illegal one."""
    out = render(sliced.select("Which firms have the most drug shortages?"))
    assert "JOINS available" in out and "many -> one" in out


def test_a_stuffed_prompt_is_unchanged():
    out = render(CatalogueIndex().full_slice())
    assert "JOINS available" not in out
    assert "every metric aggregates over ONE table" in out


def test_resolved_and_raw_dimensions_are_marked_in_both_modes(sliced):
    for sl in (CatalogueIndex().full_slice(), sliced.select("recalls by firm")):
        out = render(sl)
        if "recall_firm" in out:
            assert "RAW feed text" in out
        if "firms.name" in out:
            assert "RESOLVED entity" in out


# ---------------------------------------------------------------- the build-time profile
def test_a_column_is_findable_by_the_values_inside_it():
    """The whole point of profiling. `classification` is not a word anyone uses; `Class I` is,
    and it lives in the data rather than in `catalog.py`. Matching on identifiers alone can
    only serve questions already phrased in schema vocabulary."""
    from triage.serve.catalog_index import profile_text
    assert "Class I" in profile_text("recalls.classification")
    assert "Injection" in profile_text("shortages.dosage_form")


def test_the_index_works_with_no_profile_at_all():
    """A clean clone can index the catalogue before anything is built. Missing profile data
    degrades REACH — it must never break correctness, so this asserts the fallback rather
    than assuming it."""
    import triage.serve.catalog_index as ci
    saved = ci._PROFILE
    try:
        ci._PROFILE = {"tables": {}}
        entries = ci.build_entries()
        assert len(entries) == (len(catalog.METRICS) + len(catalog.measure_columns())
                                + len(catalog.DIMENSIONS) + len(catalog.FILTERS))
        idx = ci.CatalogueIndex(stuff_below=0)
        assert idx.select("which firms have the most shortages").metrics
    finally:
        ci._PROFILE = saved


def test_profiled_text_never_leaks_free_text_columns():
    """A sample of `reason_for_recall` is a paragraph. Indexing one would swamp every other
    entry's term weights, so free-text columns are profiled without values by design."""
    from triage.serve.catalog_index import profile_text
    assert len(profile_text("recalls.reason_for_recall").split()) < 25


def test_dense_retrieval_is_a_seam_that_is_off_by_default():
    """Off because it was measured, not because it is unfinished: LSA learns co-occurrence
    from the corpus it is given, and 126 short entries cannot teach it that `injectable`
    means `Injection`. The fusion stays wired so a real embedder is a constructor argument."""
    import triage.serve.catalog_index as ci
    assert ci.DENSE_WEIGHT == 0.0
    idx = ci.CatalogueIndex(stuff_below=0)
    assert idx.rank_hybrid("recalls by classification"), "sparse-only must still rank"

    calls = []

    def fake_embed(question, entries):
        calls.append(question)
        return [(entries[0].name, 1.0)]

    hybrid = ci.CatalogueIndex(stuff_below=0, embed_fn=fake_embed)
    assert hybrid.rank_hybrid("recalls by classification")
    assert calls, "an embed_fn must actually be consulted"


# ---------------------------------------------------------------- coarse stage: subjects
def test_subjects_narrow_to_the_named_tables_and_their_neighbours():
    """The coarse half of two-stage retrieval. `firms` comes along unnamed because a plan
    that groups shortages by firm needs it, and the planner should not have to know that."""
    idx = CatalogueIndex(stuff_below=0)
    sl = idx.select("which firms have the most shortages", subjects=["shortages"])
    assert sl.tables == {"shortages", "firms"}


def test_subjects_are_a_list_because_one_node_can_span_several():
    """A question about shortages AND recalls names both; narrowing to whichever was written
    first would cost the answer."""
    idx = CatalogueIndex(stuff_below=0)
    q = "which firms have the most shortages and how many recalls"
    both = idx.select(q, subjects=["shortages", "recalls"])
    assert {"shortages", "recalls"} <= both.tables
    one = idx.select(q, subjects=["shortages"])
    assert "recalls" not in one.tables
    assert len(render(both)) > len(render(one))


def test_a_wrong_subject_does_not_starve_the_fine_stage():
    """Recall over precision, deliberately. A missing column is a refusal and nothing
    downstream can recover it, so a coarse stage that matches nothing is ignored rather than
    obeyed — the failure mode of the optimisation must not be worse than not having it."""
    idx = CatalogueIndex(stuff_below=0)
    sl = idx.select("which firms have the most shortages", subjects=["chunks"])
    assert sl.metrics or sl.measure_columns


def test_no_subjects_means_do_not_narrow():
    idx = CatalogueIndex(stuff_below=0)
    assert idx.select("shortages by dosage form", subjects=[]).tables == \
        idx.select("shortages by dosage form").tables


def test_the_coarse_stage_is_what_makes_a_wide_catalogue_fit(monkeypatch):
    """The whole point, measured rather than asserted. Today's six tables barely exercise
    this — at 100 tables and ~1,700 columns the full catalogue is ~23k tokens on EVERY call,
    and naming the subject cuts it by roughly 80%."""
    import triage.serve.catalog_index as ci
    from triage.core import catalog

    tables = dict(catalog.TABLES)
    dims, filts, roles = dict(catalog.DIMENSIONS), dict(catalog.FILTERS), dict(catalog.ROLES)
    fks = list(catalog.FKS)
    descs = dict(catalog.TABLE_DESC)
    for i in range(94):
        t = f"ops_{i:02d}"
        cols = {f"{t}_id": "text", "firm_id": "text"}
        cols |= {f"attr_{j}": "text" for j in range(12)}
        cols |= {f"qty_{j}": "int" for j in range(3)}
        tables[t] = cols
        descs[t] = f"operational subject {i}"
        fks.append({"child": t, "parent": "firms", "on": ("firm_id", "firm_id")})
        for c, ty in cols.items():
            roles[f"{t}.{c}"] = ("key" if c.endswith("_id")
                                 else "additive" if ty == "int" else "categorical")
        for j in range(6):
            dims[f"{t}_a{j}"] = f"{t}.attr_{j}"
            filts[f"{t}_a{j}"] = f"{t}.attr_{j}"
    monkeypatch.setattr(catalog, "TABLES", tables)
    monkeypatch.setattr(catalog, "TABLE_DESC", descs)
    monkeypatch.setattr(catalog, "DIMENSIONS", dims)
    monkeypatch.setattr(catalog, "FILTERS", filts)
    monkeypatch.setattr(catalog, "ROLES", roles)
    monkeypatch.setattr(catalog, "FKS", fks)
    monkeypatch.setattr(ci, "_PROFILE", {"tables": {}})

    idx = ci.CatalogueIndex(stuff_below=0)
    assert len(catalog.TABLES) == 100
    q = "which firms have the most shortages"
    flat = len(render(idx.select(q)))
    narrowed = len(render(idx.select(q, subjects=["shortages"])))
    assert narrowed < flat * 0.4, f"expected a large cut, got {flat} -> {narrowed}"


# ---------------------------------------------------------------- what is IN a column
def test_a_short_value_list_is_shown_complete():
    """A name and a type do not say what is in a column, so `classification = 'Class 1'` and
    `status = 'ongoing'` are the natural guesses and both return zero rows — which reads
    exactly like a true absence. `availability` is the sharpest case: it holds "Unavailable"
    AND "Unvailable", the feed's own typo, and nothing but the data could tell a model that."""
    from triage.serve.catalog_index import column_hint
    hint = column_hint("recalls.classification")
    assert hint.startswith("one of:")
    for v in ("Class I", "Class II", "Class III"):
        assert f"'{v}'" in hint


def test_a_long_value_list_gives_examples_instead_of_claiming_completeness():
    """Saying "one of" about a sample would be a lie that costs an answer."""
    from triage.serve.catalog_index import column_hint
    hint = column_hint("shortages.norm_drug")
    assert hint.startswith("e.g.") and "one of" not in hint


def test_a_date_column_states_the_STORED_format():
    """Two feeds disagree upstream — shortages publish MM/DD/YYYY, enforcement YYYYMMDD —
    and ingest normalises both, so the form a filter must match is neither source's."""
    from triage.serve.catalog_index import column_hint
    assert column_hint("recalls.recall_initiation_date").startswith("stored as YYYY-MM-DD")


def test_an_identifier_shows_an_example_so_it_is_recognisable_as_constructed():
    from triage.serve.catalog_index import column_hint
    assert "FIRM-" in column_hint("firms.firm_id")


def test_an_integer_column_is_not_quoted():
    """`is_registrant` shown as '1' invites a quoted filter on a numeric column, which the
    filter-type check would then reject — a round trip for something free to get right."""
    from triage.serve.catalog_index import column_hint
    hint = column_hint("firms.is_registrant")
    assert "'1'" not in hint and "1" in hint


def test_everything_groupable_is_also_filterable():
    """A dimension a model can group by but not narrow by has no legal way to be constrained,
    so the model reaches for whatever compiles: asked for voluntary recalls it filtered
    `recall_firm = 'Voluntary'`, which returns rows and means nothing."""
    assert not set(catalog.DIMENSIONS) - set(catalog.FILTERS)


def test_a_date_column_states_its_COVERAGE_not_just_its_format():
    """A format tells a model how to write a filter; coverage tells it what the numbers
    mean. Both feeds are cut off mid-2026 by the snapshot, so the newest year holds about
    eight months — and `posting_year` is a first-class dimension, so a year-on-year
    comparison is a question the catalogue actively invites."""
    from triage.serve.catalog_index import column_hint
    hint = column_hint("shortages.initial_posting_date")
    assert "covers" in hint and "2012" in hint


def test_a_partial_final_year_is_flagged_as_such():
    """The natural mistake is reading a partial year as a collapse in demand. Nothing else
    in the prompt would tell a model the calendar is the cause."""
    from triage.serve.catalog_index import column_hint
    hint = column_hint("recalls.recall_initiation_date")
    assert "PARTIAL" in hint and "do not compare it with earlier full years" in hint
