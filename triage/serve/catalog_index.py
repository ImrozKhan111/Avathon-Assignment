"""Retrieval over the semantic layer — so the catalogue does not have to fit in a prompt.

Today's catalogue is 19 metrics and serialises to ~1.3k tokens, which belongs in the prompt:
retrieval over 19 items adds a hop whose failure mode is unrecoverable, since a metric the
retriever drops cannot be recovered downstream. That stops being true fast.

    6 tables / 69 entries        5 KB     ~1.3k tokens
    25 tables / 570 entries     41 KB    ~10k tokens
    100 tables / 1,700 entries 124 KB    ~31k tokens
    400 tables / 6,700 entries 488 KB   ~122k tokens

At the third row you are paying 31k tokens on every call to describe columns the question
will never touch; at the fourth the catalogue alone approaches the context window. So the
prompt has to carry a SLICE, and this module chooses it.

WHY TOP-K IS THE WRONG SHAPE

The obvious approach — embed every metric, retrieve the best ten — produces a set that may
not be a query. A plan is a connected subgraph: a metric fixes the GRAIN, and every dimension
and filter in the plan must be reachable from that grain across the FK edges. Retrieve ten
excellent metrics from six different grains and you have handed the model a catalogue in
which most combinations are illegal, which is worse than a smaller one where they are not.

So selection is retrieve-then-close:

    1. RANK every entry against the question — lexical overlap and LSA, fused by rank.
    2. TAKE THE GRAIN from the best-ranked metrics. That single choice is what makes the
       rest coherent, and it is the choice a flat top-k never makes.
    3. CLOSE OVER THE SCHEMA GRAPH: keep only entries reachable from that grain, and carry
       the FK edges along the path so the join is expressible.
    4. PIN what the pipeline needs regardless of the question — `firm_id` above all, because
       the entity linker's whole handoff is a filter on it, and a slice without it makes the
       resolved-entity check unsatisfiable.

WHY THIS IS SAFE TO DO AT ALL

Retrieval introduces a failure the stuffed prompt did not have: the right metric may not be
in the slice. That is survivable here only because everything downstream still validates —
the catalogue-closed enums, the four semantic checks, the two entity checks. A slice missing
the needed metric produces a REFUSAL ("no measure expresses that"), not a wrong number. The
degradation is visible instead of silent, which is the property that makes the trade
acceptable. Recall is measured in `eval/run_catalog_index.py`, and it is measured because it
is now the thing most likely to be wrong.
"""
from __future__ import annotations
import json
import math
import os
import re

from triage import ROOT
from dataclasses import dataclass, field

from ..core import catalog
from ..core.retrieval import rrf
from .text import tokens as _stemmed

# Below this many entries, slicing is not worth its own failure mode: the whole catalogue is
# cheap, cached, and cannot drop the answer. Above it, retrieval starts paying.
STUFF_BELOW_ENTRIES = 150

# Entries pinned into every slice regardless of the question. Not a convenience: the entity
# linker hands the SQL agent a `firm_id`, and `check_resolved_entity_used` REQUIRES a filter
# on it. A slice without `firm_id` makes correct plans impossible to express.
ALWAYS = {"filters": {"firm_id"}, "dimensions": {"firm"}}

TOP_METRICS = 12
TOP_DIMENSIONS = 20
TOP_FILTERS = 20

# Weight on WHAT AN ENTRY IS over what its description says about it. Without this, an
# entry whose prose happens to share a function word with the question outranks the metric
# whose NAME is the question's subject — "How many documents are in the corpus?" ranked
# `discontinued_count` (sharing "the") above `document_count`.
NAME_WEIGHT = 3.0
DESC_WEIGHT = 1.0
# Floor on the length normaliser. Dividing by sqrt(len) alone inflates short entries: the
# `cik` filter is three tokens, so one shared token scored it above a metric that contains
# the same token twice in a fuller description.
MIN_NORM_TOKENS = 8

# Hybrid retrieval over the catalogue. Sparse leads because a question phrased in schema
# vocabulary must still match exactly; dense would be reach for the ones that are not.
#
# DENSE IS OFF, and the measurement is the reason. Swept against both the retrieval cases and
# a set of deliberately paraphrased questions ("how severe were the recalls" for
# `classification`):
#
#     dense weight   gold cases   paraphrase reached   in top-10
#       0.0 (off)       19/19            7/8              6/8
#       0.4             19/19            7/8              6/8
#       0.8             18/19            7/8              5/8
#
# It buys nothing and eventually costs. The reason is structural, not a tuning failure: LSA
# learns which terms CO-OCCUR, from the corpus it is given, and 126 short catalogue entries is
# a thin corpus. It can relate `recall` to `classification` because they appear together; it
# cannot relate `injectable` to `Injection`, because nothing in the catalogue ever writes the
# first word. No weight fixes that.
#
# What DID buy reach was giving entries real descriptions — the build-time profile below —
# which took paraphrase coverage from 5/8 to 7/8. Genuine paraphrase beyond that needs a real
# embedder, and `embed_fn` is the seam: pass one and the fusion is already wired.
SPARSE_WEIGHT = 1.0
DENSE_WEIGHT = 0.0
DENSE_POOL = 40

# How much of a column's contents to show. Enough to write a working filter, not enough for
# one wide column to cost more than the rest of the catalogue: `generic_name` values run past
# 60 characters and three of them buy nothing a truncated two do not.
HINT_EXAMPLES = 2
HINT_VALUE_CHARS = 46

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> list[str]:
    """Stemmed, via the shared primitive. "documents" and "document" are the same word, and
    a metric's name is singular while a question is usually plural — unstemmed, the question
    "how many documents" misses `document_count` entirely."""
    return _stemmed(s, min_len=2)


def _split_identifier(name: str) -> list[str]:
    return _tokens(name.replace("_", " ").replace(".", " "))


@dataclass
class Entry:
    kind: str            # "metric" | "dimension" | "filter"
    name: str
    name_text: str       # the identifier and its column — what the entry IS
    desc_text: str       # prose about it, if any
    table: str           # which table it lives on — the graph key
    grain: str | None = None

    @property
    def text(self) -> str:
        return f"{self.name_text} {self.desc_text}".strip()


@dataclass
class Slice:
    metrics: list[str] = field(default_factory=list)
    measure_columns: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: list[str] = field(default_factory=list)
    grain: str | None = None
    tables: set[str] = field(default_factory=set)
    stuffed: bool = False       # was the whole catalogue used?

    def as_trace(self) -> dict:
        return {"stuffed": self.stuffed, "grain": self.grain,
                "tables": sorted(self.tables), "metrics": self.metrics,
                "measure_columns": self.measure_columns,
                "dimensions": self.dimensions, "filters": self.filters}


def _table_of(column_expr: str) -> str:
    """`substr(shortages.initial_posting_date, 1, 4)` -> `shortages`. Dimensions may be SQL
    expressions, so the table is found rather than assumed."""
    m = re.search(r"\b([a-z_]+)\.[a-z_]+", column_expr or "")
    return m.group(1) if m else ""


_PROFILE: dict | None = None


def profile() -> dict:
    """The build-time database profile, if it has been built.

    Loaded lazily and tolerated when absent: a clean clone can index the catalogue before
    anything has been built, it just indexes identifiers alone — the behaviour this file had
    before profiling existed. Missing data degrades reach, never correctness.
    """
    global _PROFILE
    if _PROFILE is None:
        path = os.path.join(ROOT, "data", "catalog_profile.json")
        try:
            with open(path) as f:
                _PROFILE = json.load(f)
        except (OSError, ValueError):
            _PROFILE = {"tables": {}}
    return _PROFILE


def column_hint(qualified: str) -> str:
    """What a model needs in order to write a WORKING filter on this column.

    A name and a type do not say what is in a column, so `classification = 'Class 1'` and
    `status = 'ongoing'` are the natural guesses, and both return zero rows — which reads
    exactly like a true absence. The profile knows the answer and was only being used for
    retrieval; this puts it in the prompt.

    Three things, each earning its tokens:
      * the COMPLETE value list when a column has few enough. `availability` holds both
        "Unavailable" and "Unvailable" — the feed's own typo — which nothing else could tell
        a model, and knowing the list is exhaustive is what lets it stop guessing.
      * the stored DATE FORMAT. Two feeds disagree upstream (MM/DD/YYYY and YYYYMMDD) and
        ingest normalises both, so the form a filter must match is neither source's.
      * for identifiers, an EXAMPLE and, where the column agrees on one, a pattern — enough
        to recognise an id as constructed rather than invent one.
    """
    table, _, _c = qualified.partition(".")
    t = profile().get("tables", {}).get(table, {})
    col = next((c for c in t.get("columns", []) if c["column"] == qualified), {})
    if not col:
        return ""
    numeric = catalog.column_type(qualified) == "int"

    def q(v: str) -> str:
        # An int shown as '1' invites a quoted filter on a numeric column. Cheap to get
        # right, and the filter-type check would only reject it afterwards.
        v = str(v)
        return v if numeric else f"'{v[:HINT_VALUE_CHARS]}'"

    vals = col.get("values") or []
    if vals and col.get("complete"):
        return "one of: " + ", ".join(q(v) for v in vals)
    if col.get("format"):
        hint = f"stored as {col['format']}"
        lo, hi = (col.get("range") or ["", ""])[:2] or ["", ""]
        if lo and hi:
            hint += f"; covers {lo} to {hi}"
            # The snapshot cuts mid-year, so the newest year is a PARTIAL one — 2026 holds
            # about eight months. Nothing else would tell a model that, and the natural
            # mistake is a year-on-year comparison that reports a collapse which is really
            # the calendar. Grouping by year is a first-class dimension here, so this is a
            # question the catalogue actively invites.
            if hi[5:] < "12-31":
                hint += (f". WARNING: {hi[:4]} is PARTIAL (ends {hi}) — do not compare it "
                         f"with earlier full years")
        return hint
    bits = []
    if col.get("pattern"):
        bits.append(f"pattern {col['pattern']}")
    ex = col.get("examples") or vals
    if ex:
        bits.append("e.g. " + ", ".join(q(v) for v in ex[:HINT_EXAMPLES]))
    return "; ".join(bits)


def profile_text(qualified: str) -> str:
    """What is actually IN a column, as searchable text: its role, and the values a person
    would name. Nobody asks to "group by classification" — they ask how severe the recalls
    were, and the word that matches is `Class I`, which lives in the data and not in the
    schema. This is the reach an identifier-only index cannot have."""
    table, _, _col = qualified.partition(".")
    t = profile().get("tables", {}).get(table, {})
    col = next((c for c in t.get("columns", []) if c["column"] == qualified), {})
    parts = [t.get("desc", ""), col.get("role", "")]
    parts += [str(v) for v in col.get("values", [])]
    if "range" in col:
        parts += [str(v) for v in col["range"]]
    return " ".join(p for p in parts if p)


def build_entries() -> list[Entry]:
    """Every addressable thing in the semantic layer, as one searchable list.

    Derived from `catalog.py` itself, so a metric added there is retrievable the moment it
    exists — the same property the stuffed prompt had, kept.
    """
    out: list[Entry] = []
    for name, m in catalog.METRICS.items():
        out.append(Entry("metric", name,
                         name_text=" ".join(_split_identifier(name) + [m["grain"]]),
                         desc_text=m["desc"], table=m["grain"], grain=m["grain"]))
    # Measure columns are entries too, and they have to be: with measures composed at runtime
    # a whole TABLE can have no declared metric, and grain selection used to read the grain
    # off the top-ranked METRIC. Ask "how many firms are in the data" after the firms metrics
    # were removed and nothing ranked, so the index gave up and returned the full catalogue —
    # the slice silently stopped slicing rather than failing.
    for col in catalog.measure_columns():
        table = col.split(".", 1)[0]
        out.append(Entry("column", col,
                         name_text=" ".join(_split_identifier(col.replace(".", " ")) + [table]),
                         desc_text=profile_text(col), table=table, grain=table))
    for name, col in catalog.DIMENSIONS.items():
        out.append(Entry("dimension", name,
                         name_text=" ".join(_split_identifier(name) + _split_identifier(col)),
                         desc_text=profile_text(col), table=_table_of(col)))
    for name, col in catalog.FILTERS.items():
        out.append(Entry("filter", name,
                         name_text=" ".join(_split_identifier(name) + _split_identifier(col)),
                         desc_text=profile_text(col), table=_table_of(col)))
    return out


def _idf(entries: list[Entry]) -> dict[str, float]:
    n = len(entries) or 1
    df: dict[str, int] = {}
    for e in entries:
        for t in set(_tokens(e.text)):
            df[t] = df.get(t, 0) + 1
    return {t: math.log(n / (1 + c)) + 1.0 for t, c in df.items()}


def rank(entries: list[Entry], question: str, idf: dict[str, float]) -> list[tuple[Entry, float]]:
    """IDF-weighted overlap between the question and each entry's own text.

    Deliberately not an embedding call: the catalogue is the one corpus that is fully known
    at build time and changes only when someone edits `catalog.py`, so an offline index keeps
    plan generation free of a second network dependency. `Retriever(embed_fn=...)` is the
    seam if a real embedder is wanted — the ranking is swappable, the graph closure below is
    the part that actually matters.
    """
    q = set(_tokens(question))
    scored: list[tuple[Entry, float]] = []
    for e in entries:
        name_toks, desc_toks = set(_tokens(e.name_text)), set(_tokens(e.desc_text))
        hit_name, hit_desc = q & name_toks, q & (desc_toks - name_toks)
        if not hit_name and not hit_desc:
            continue
        raw = (NAME_WEIGHT * sum(idf.get(t, 1.0) for t in hit_name)
               + DESC_WEIGHT * sum(idf.get(t, 1.0) for t in hit_desc))
        norm = math.sqrt(max(MIN_NORM_TOKENS, len(name_toks | desc_toks)))
        # How much of the entry's NAME the question actually asked for. Without it,
        # `firm_count`, `distinct_firm_count` and `distinct_recall_firm_count` all score
        # identically on the single shared token "firm" and the tie breaks alphabetically —
        # so "how many firms are in the data" settled on the shortages grain. An entry named
        # for things the question never mentioned is a worse match, and this says so.
        coverage = len(hit_name) / len(name_toks) if name_toks else 0.0
        scored.append((e, (raw / norm) * (0.5 + 0.5 * coverage)))
    scored.sort(key=lambda kv: (-kv[1], kv[0].name))
    return scored


def reachable_tables(grain: str, max_hops: int = 3) -> set[str]:
    """Tables joinable from the grain, over the same FK edges the join planner walks. Bounded
    because a plan that needs four joins to reach a dimension is a plan nobody asked for."""
    adj: dict[str, set[str]] = {t: set() for t in catalog.TABLES}
    for fk in catalog.FKS:
        adj[fk["child"]].add(fk["parent"])
        adj[fk["parent"]].add(fk["child"])
    seen, frontier = {grain}, {grain}
    for _hop in range(max_hops):
        nxt = {n for t in frontier for n in adj.get(t, set())} - seen
        if not nxt:
            break
        seen |= nxt
        frontier = nxt
    return seen


class CatalogueIndex:
    """Chooses the slice of the semantic layer a question needs.

    Built once per process — the catalogue changes only when someone edits `catalog.py`.
    """

    def __init__(self, stuff_below: int = STUFF_BELOW_ENTRIES, embed_fn=None):
        self.entries = build_entries()
        self.embed_fn = embed_fn
        self._lsa = None
        self.idf = _idf(self.entries)
        self.stuff_below = stuff_below

    @property
    def lsa(self):
        """A dense index over the same entry texts, built lazily and only once.

        Deliberately the SAME machinery the document retriever uses (TF-IDF -> truncated SVD,
        numpy, no network), so there is one dense implementation in the repo rather than two.
        The value of a dense side here is smaller than it is over documents and it is worth
        being plain about why: LSA learns which terms co-occur, and it can only learn that
        from the corpus it is given. 126 short catalogue entries is a thin corpus, so it
        relates `recall`/`classification` (they appear together) but cannot relate
        `injectable` to `Injection` — nothing in the catalogue ever writes the first word.

        Real paraphrase needs a real embedder, which is what `embed_fn` is for. The structure
        is here so that swapping it in is a constructor argument rather than a rewrite.
        """
        if self._lsa is None:
            from ..core.retrieval import LsaIndex
            texts = [e.text for e in self.entries]
            self._lsa = LsaIndex.build([e.name for e in self.entries], texts)
        return self._lsa

    def rank_hybrid(self, question: str) -> list[tuple[Entry, float]]:
        """Sparse and dense over the catalogue, fused by RANK rather than score.

        Same reason as in document retrieval: IDF-overlap magnitudes and cosine similarities
        do not share a scale, and normalising them against each other is the step that usually
        goes wrong. RRF only needs the ordering.

        Sparse leads. A question phrased in schema vocabulary must still match exactly, and
        the dense side exists to add reach for the questions that are not — so it is weighted
        below, not equal.
        """
        sparse = rank(self.entries, question, self.idf)
        if not self.embed_fn and DENSE_WEIGHT <= 0:
            return sparse            # nothing to fuse; do not pay for the SVD either
        by_name = {e.name: e for e in self.entries}
        dense_pairs = (self.embed_fn(question, self.entries) if self.embed_fn
                       else self.lsa.search(question, k=DENSE_POOL))
        fused = rrf([(e.name, sc) for e, sc in sparse], list(dense_pairs),
                    weights=[SPARSE_WEIGHT, DENSE_WEIGHT])
        return [(by_name[n], sc) for n, sc in fused if n in by_name]

    def full_slice(self) -> Slice:
        return Slice(metrics=list(catalog.METRICS), measure_columns=catalog.measure_columns(),
                     dimensions=list(catalog.DIMENSIONS), filters=list(catalog.FILTERS),
                     tables=set(catalog.TABLES), stuffed=True)

    def select(self, question: str, subjects: list[str] | None = None) -> Slice:
        """`subjects` is the coarse stage: table names the planner said this node is about.

        Two-stage retrieval is what makes a wide catalogue tractable — rank tables, then rank
        columns WITHIN them, rather than one flat ranking over every column in the warehouse.
        The tables are widened by the join graph before use, because a plan that groups
        recalls by firm needs `firms` whether or not the planner thought to name it, and they
        are ignored entirely if they would leave nothing to rank. A coarse stage that can
        starve the fine stage is worse than no coarse stage: a missing column is a refusal,
        and unlike a wrong plan there is nothing downstream that can recover it.
        """
        if len(self.entries) < self.stuff_below:
            # Small catalogue: stuffing cannot drop the answer, and slicing can. Keeping the
            # cheap path exactly as it was means turning this on is not a behaviour change
            # for anyone whose catalogue still fits.
            return self.full_slice()

        ranked = self.rank_hybrid(question)
        allowed: set[str] = set()
        if subjects:
            # Widened by one hop of the join graph before use: a plan that groups recalls by
            # firm needs `firms` whether or not the planner thought to name it.
            allowed = set(subjects)
            for t in list(allowed):
                allowed |= reachable_tables(t, max_hops=1)
            narrowed = [(e, sc) for e, sc in ranked if e.table in allowed]
            if narrowed:                      # never let the coarse stage starve the fine one
                ranked = narrowed
        if not ranked:
            return self.full_slice()          # nothing matched; better broad than empty

        metrics = [e for e, _s in ranked if e.kind == "metric"][:TOP_METRICS]

        # ONE grain. This is the decision a flat top-k never makes, and every reachability
        # question below depends on it.
        #
        # The grain comes from the best-ranked thing that HAS one — a declared metric or a
        # measurable column. Reading it off metrics alone worked only while every table had a
        # metric; now that most measures are composed, a question about `firms` or `documents`
        # ranks columns and no metric at all.
        anchor = next((e for e, _s in ranked if e.grain), None)
        if anchor is None:
            return self.full_slice()
        grain = anchor.grain
        tables = reachable_tables(grain)
        if subjects:
            # The coarse stage narrows the fine stage's REACH too, not just its ranking:
            # otherwise a dimension from a table nobody named still lands in the prompt
            # because it happens to be joinable. Intersected rather than replaced, so a
            # subject that cannot be joined to the grain cannot smuggle in an unreachable
            # column — and never emptied, since a grain with no tables renders nothing.
            narrowed_tables = tables & allowed
            if narrowed_tables:
                tables = narrowed_tables

        keep_metrics = [e.name for e in metrics if e.grain == grain]
        dims = [e.name for e, _s in ranked
                if e.kind == "dimension" and e.table in tables][:TOP_DIMENSIONS]
        filts = [e.name for e, _s in ranked
                 if e.kind == "filter" and e.table in tables][:TOP_FILTERS]

        for name in ALWAYS["dimensions"]:
            if name in catalog.DIMENSIONS and name not in dims:
                dims.append(name)
        for name in ALWAYS["filters"]:
            if name in catalog.FILTERS and name not in filts:
                filts.append(name)

        # Measure columns are bounded by TABLE WIDTH, not by catalogue size. Listing every
        # column of every reachable table put the slice at 78% of the full catalogue, which
        # defeats the point of slicing at all. What a measure actually needs is the grain's
        # own columns — that is where an aggregate usually lands — plus the KEYS of the tables
        # around it, which is how a child is counted from a parent grain. Everything else is
        # a column you could aggregate but would have no reason to.
        cols = [c for c in catalog.measure_columns() if c.startswith(f"{grain}.")]
        cols += [c for c in catalog.measure_columns()
                 if c.split(".", 1)[0] in tables and catalog.role(c) == "key"
                 and not c.startswith(f"{grain}.")]
        return Slice(metrics=keep_metrics, measure_columns=cols, dimensions=dims,
                     filters=filts, grain=grain, tables=tables, stuffed=False)


def render(sl: Slice) -> str:
    """The prompt text for a slice. Identical in shape to the full catalogue, so the model
    sees one format whether the catalogue was sliced or stuffed."""
    metrics = "\n".join(f"  {n:<28} {catalog.METRICS[n]['desc']}  "
                        f"[counts {catalog.METRICS[n]['grain']}]" for n in sl.metrics)
    dims = "\n".join(
        f"  {n:<28} {catalog.DIMENSIONS[n]}"
        + ("   <- RESOLVED entity: one row per real company"
           if catalog.DIMENSIONS[n].startswith("firms.") else
           "   <- RAW feed text: one company appears under several spellings"
           if n in catalog.RAW_ENTITY_DIMENSIONS else "")
        for n in sl.dimensions)
    def _filter_line(n: str) -> str:
        col = catalog.FILTERS[n]
        head = f"  {n:<28} {col} ({catalog.column_type(col)})"
        hint = column_hint(col)
        return f"{head}\n{'':<31}{hint}" if hint else head

    filters = "\n".join(_filter_line(n) for n in sl.filters)
    head = ("METRICS — every metric aggregates over ONE table (its grain).\n" if sl.stuffed
            else f"METRICS — selected for this question; all aggregate over `{sl.grain}`.\n")
    joins = ""
    if not sl.stuffed:
        edges = [f"  {fk['child']} many -> one {fk['parent']} "
                 f"on {fk['child']}.{fk['on'][0]} = {fk['parent']}.{fk['on'][1]}"
                 for fk in catalog.FKS
                 if fk["child"] in sl.tables and fk["parent"] in sl.tables]
        if edges:
            joins = ("\n\nJOINS available from this grain (the compiler walks these; you do "
                     "not write them).\n" + "\n".join(edges))
    # Grouped by role, because the ROLE is the rule: it decides which aggregates are legal,
    # and listing 69 columns without it would invite `sum` on an identifier — valid SQL,
    # meaningless number. Printing the permitted aggregates beside each group is cheaper than
    # a rejection and a repair round trip.
    by_role: dict[str, list[str]] = {}
    for c in sl.measure_columns:
        by_role.setdefault(catalog.role(c) or "?", []).append(c)
    lines = []
    for r in sorted(by_role):
        allowed = sorted(a for a, roles in catalog.AGG_ROLES.items() if r in roles)
        lines.append(f"  {r} columns — {', '.join(allowed)}\n"
                     + "\n".join(f"      {c}" for c in sorted(by_role[r])))
    measures = ("\n\nMEASURES — compose one when no metric above fits: "
                '{\"agg\": ..., \"column\": ..., \"distinct\": ...}. Use column \"rows\" '
                "for a plain row count. An aggregate not listed for a column's role is "
                "rejected.\n" + "\n".join(lines)) if sl.measure_columns else ""
    return (f"{head}{metrics}{measures}\n\n"
            f"DIMENSIONS — legal GROUP BY columns.\n{dims}\n\n"
            f"FILTERS — legal WHERE columns, with their type.\n{filters}{joins}")
