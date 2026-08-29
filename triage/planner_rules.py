"""NL -> QueryPlan, and the structured/documents/both route. The KEYLESS stand-in for an
LLM planner.

The architecture rests on the model only ever filling a typed `QueryPlan`; a deterministic
compiler does the rest. The planner is therefore swappable: this module produces the exact
same `QueryPlan` an LLM would, so the whole downstream pipeline is demonstrable end-to-end
with no API key.

Nothing here is a hand-written keyword table. Two things used to be, and both are now
derived from artefacts that already exist:

  * metric / dimension selection — matched against the CATALOGUE'S OWN `desc` text. Every
    metric already documents itself ("Class I recalls — reasonable probability of serious
    harm"); scoring a question against those descriptions means adding a metric to
    `catalog.py` makes it reachable from natural language immediately, with no second list
    to update and no chance of the two drifting apart.
  * firm mentions — looked up in `entity_alias`, the table the resolver wrote. The surface
    forms it matches are the ones some FDA feed actually published.

The route decision is likewise measured, not listed: a question is compared against the
metric descriptions and against the document corpus, and goes wherever it scores better.
"""
from __future__ import annotations
import math
import re
from collections import Counter

from . import catalog
from .plan import QueryPlan
from .text import stem as _stem, tokens as _stemmed_tokens
from .errors import OutOfScope

# A mention must be distinctive enough to be worth trusting. Derived, not listed: a
# single-token firm name occurring in more than this share of document chunks is being used
# as an ordinary English word, not as a company reference.
_AMBIGUITY_DF = 0.02
_MIN_ANCHOR_LEN = 4
# Below this similarity, the catalogue has nothing to say about the question.
_MIN_METRIC_SIM = 0.06


def _tokens(s: str) -> list[str]:
    return _stemmed_tokens(s, min_len=2)


class _TextMatcher:
    """Tiny IDF-weighted cosine matcher over a labelled set of short descriptions."""

    def __init__(self, labelled: dict[str, str]):
        self.labels = list(labelled)
        docs = [_tokens(labelled[k]) for k in self.labels]
        n = max(len(docs), 1)
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, toks: list[str]) -> dict[str, float]:
        v = {t: self.idf.get(t, 0.0) for t in set(toks) if self.idf.get(t, 0.0) > 0}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def score(self, question: str) -> list[tuple[str, float]]:
        q = self._vec(_tokens(question))
        out = []
        for label, v in zip(self.labels, self.vecs):
            out.append((label, sum(q.get(t, 0.0) * x for t, x in v.items())))
        return sorted(out, key=lambda kv: -kv[1])


# ---------------------------------------------------------------- metric structure
# A metric's SQL states whether it is general or conditional, so we read that rather than
# maintaining a parallel description of it. `SUM(CASE WHEN status = 'Current' ...)` is a
# SPECIALISATION of `COUNT(*)`: it answers the same question under an extra condition.
#
# This matters because description similarity alone picks specialisations far too eagerly.
# `shortage_count` is described as "number of shortage records" — the shortest, most generic
# text in the catalogue — so IDF similarity always preferred a longer, rarer-worded sibling
# like `discontinued_count`. Asking "which firms have the most drug shortages" selected
# "shortage records where the product is being discontinued", which is a different question.
#
# The fix is to require that a conditional metric's own literal ('Current', 'Class I',
# 'Ongoing') is actually mentioned before it can be chosen. The condition is right there in
# the SQL; nothing has to be written down twice.
_COND_LITERAL = re.compile(r"=\s*'([^']+)'|LIKE\s*'%([^']*[^%'])%'")


def metric_conditions(metric: str) -> list[str]:
    """Literals a metric filters on, read out of its compiled SQL."""
    sql = catalog.METRICS[metric]["sql"]
    return [(a or b).strip().lower() for a, b in _COND_LITERAL.findall(sql)]


def _condition_met(metric: str, question: str) -> bool:
    """A conditional metric is eligible only if the question mentions its condition.

    Matching is on a stem so 'discontinued'/'discontinuation' both satisfy `%iscontinu%`,
    and 'class i' is matched as a phrase so it does not fire on the bare word 'class'.
    """
    conds = metric_conditions(metric)
    if not conds:
        return True                      # unconditional: always eligible
    q = re.sub(r"[^\w\s]", " ", question.lower())
    return any(c in q for c in conds)


def _general_metric_for(grain: str) -> str | None:
    """The plain count for a grain — the sensible default when no condition was named."""
    for m, d in catalog.METRICS.items():
        if d["grain"] == grain and not metric_conditions(m) and d["sql"].strip() == "COUNT(*)":
            return m
    return None


def _grain_matcher() -> _TextMatcher:
    """Score a question against each grain using the vocabulary of that table's own columns
    plus its metrics' descriptions — all of it already in the catalogue."""
    per: dict[str, list[str]] = {}
    for m, d in catalog.METRICS.items():
        per.setdefault(d["grain"], []).append(f"{m.replace('_', ' ')} {d['desc']}")
    for g in list(per):
        per[g].append(" ".join(c.replace("_", " ") for c in catalog.TABLES.get(g, {})))
        per[g].append(g.replace("_", " "))
    return _TextMatcher({g: " ".join(v) for g, v in per.items()})


def _metric_matcher() -> _TextMatcher:
    return _TextMatcher({m: f"{m.replace('_', ' ')} {d['desc']}"
                         for m, d in catalog.METRICS.items()})


def _dimension_matcher() -> _TextMatcher:
    return _TextMatcher({d: f"{d.replace('_', ' ')} {col.replace('.', ' ').replace('_', ' ')}"
                         for d, col in catalog.DIMENSIONS.items()})


# "which FIRMS have...", "by DRUG", "per YEAR" — in English the grouping column is the noun
# governed by the interrogative or by "by/per/each". This is a syntactic pattern over
# function words, not a list of domain terms: it works for any dimension name the catalogue
# grows, without being told what the dimensions are.
_HEAD_NOUN = re.compile(
    r"\b(?:which|what|by|per|each|every)\s+(?:the\s+)?([a-z]+)(?:\s+([a-z]+))?", re.I)


def _head_nouns(question: str) -> list[str]:
    out = []
    for m in _HEAD_NOUN.finditer(question):
        for g in m.groups():
            if g:
                out.append(g.lower().rstrip("s"))
    return out


def _dimension_names_for(dim: str) -> set[str]:
    """Tokens that name this dimension: its catalogue name and its column name."""
    col = catalog.DIMENSIONS[dim]
    raw = f"{dim} {col.split('.')[-1] if '.' in col else col}"
    # Drop numerals and 1-2 character fragments. Expression dimensions carry the literal
    # arguments of substr(...) ("1", "4"), and stemming "is_registrant" yields "i" — which
    # matched the ordinary English word "is" in "what IS the remedy...", routing a pure
    # document question to the structured planner.
    return {t.rstrip("s") for t in re.sub(r"[^a-z0-9]+", " ", raw.lower()).split()
            if len(t) > 2 and not t.isdigit()}


_METRICS = _metric_matcher()
_DIMS = _dimension_matcher()
_GRAINS = _grain_matcher()


# ---------------------------------------------------------------- routing
# Routing turned out NOT to be a vocabulary problem, which is worth recording because three
# plausible derived signals were tried and all three failed:
#
#   * similarity to metric descriptions — scored HIGHER for document questions ("remedy if a
#     supplier delivers late" = 0.59) than for structured ones ("which firms have the most
#     drug shortages" = 0.31), because clause prose and metric prose share vocabulary.
#   * top BM25 score against the corpus — saturated near 1.0 for almost every question.
#   * log-likelihood ratio between a catalogue language model and a document language model
#     — the document corpus is 200k words against a few hundred catalogue words, so nearly
#     everything looks document-like.
#
# What actually separates them is the FORM of the question. "How many X" and "which X by Y"
# request an aggregate; "what does it say about X" requests text. So routing keys on two
# structural facts that are already computed for other reasons:
#
#   * does the head noun name a catalogue dimension?      (derived from catalog.DIMENSIONS)
#   * does the question use an aggregating interrogative? (grammar, like _HEAD_NOUN)
#
# The interrogative set below is grammar — closed-class function words, not domain terms. It
# does not grow when the catalogue does, and it carries no assumption about pharmaceuticals.
_AGGREGATE_FORM = re.compile(
    r"\bhow many\b|\bhow much\b|\bnumber of\b|\bcount\b|\btotal\b|\baverage\b|"
    r"\bmost\b|\bfewest\b|\btop\b|\brank\b|\bbreak ?down\b|\bper\b|\bby\b", re.I)

# BM25 on this corpus saturates, so it is used only as a floor: "is there anything in the
# documents at all", not "how structured is this question".
_CORPUS_FLOOR = 3.0


def _corpus_hit(con, question: str) -> float:
    from . import retrieval
    hits = retrieval.search_bm25(con, question, 3)
    return hits[0][1] if hits else 0.0


def structured_evidence(question: str, grain_hint: str | None = None) -> bool:
    """True when the question asks for an aggregate the catalogue can express."""
    heads = set(_head_nouns(question))
    names_a_dimension = any(_dimension_names_for(d) & heads for d in catalog.DIMENSIONS)
    if names_a_dimension:
        return True
    if not _AGGREGATE_FORM.search(question):
        return False
    # "how many X" only counts if X is something the catalogue actually measures
    qtok = set(_tokens(question))
    grain_words = {_stem(g.rstrip("s")) for g in catalog.TABLES}
    metric_words = {w for m in catalog.METRICS for w in _tokens(m.replace("_", " "))}
    return bool(qtok & (grain_words | metric_words))


# Decomposition used to live here as a regex split on "and". It now belongs to the gate
# (`triage/gate.py`), which is the first node and already has to tokenise the question for
# its scope check. `route` takes the pieces it produced rather than re-deriving them, so
# there is exactly one definition of what a clause is.
def route(subquestions, con=None) -> str:
    """'structured' | 'documents' | 'both'.

    The one genuinely runtime decision in the system: which sources a question needs. Each
    subquestion votes, and a question needing both gets both.

    Accepts the gate's list, or a bare string for callers that have not been through the
    gate (tests, and anything embedding the planner directly).
    """
    if isinstance(subquestions, str):
        subquestions = [subquestions]
    votes = {"structured" if structured_evidence(c) else "documents" for c in subquestions}
    if votes == {"structured", "documents"}:
        return "both"
    return votes.pop()


# ---------------------------------------------------------------- firm mentions
def known_firms(con) -> list[tuple[str, str]]:
    """Firm anchors for matching a question, most-specific first.

    Uses `firms.match_tokens` — the high-IDF tokens the resolver derived — rather than the
    full surface forms, because people write "Hospira", not "Hospira, Inc., a Pfizer
    Company". See `resolver.NameResolver.match_tokens`.
    """
    n_chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0] or 1
    has_fts = bool(con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_fts'").fetchone())
    out = []
    for firm_id, toks, n_alias in con.execute(
            "SELECT firm_id, match_tokens, n_aliases FROM firms "
            "WHERE match_tokens IS NOT NULL AND match_tokens != ''").fetchall():
        if len(toks) < _MIN_ANCHOR_LEN:
            continue
        if " " not in toks and has_fts:
            df = con.execute("SELECT count(*) FROM chunk_fts WHERE chunk_fts MATCH ?",
                             (f'"{toks}"',)).fetchone()[0]
            if df / n_chunks > _AMBIGUITY_DF:
                continue        # reads as an ordinary word, not a company reference
        out.append((firm_id, toks, n_alias))
    # more tokens = more specific; break ties toward the firm with more observed spellings,
    # which is the one the feeds actually talk about
    out.sort(key=lambda r: (-len(r[1].split()), -len(r[1]), -r[2]))
    return [(f, t) for f, t, _ in out]


def find_firm(con, question: str) -> tuple[str, str] | None:
    """Longest alias that appears in the question wins, so a specific subsidiary name beats
    a bare parent name contained inside it."""
    q = re.sub(r"[^\w\s]", " ", question.lower())
    q = re.sub(r"\s+", " ", q)
    for firm_id, surface_norm in known_firms(con):
        if re.search(rf"\b{re.escape(surface_norm)}\b", q):
            return firm_id, surface_norm
    return None


# ---------------------------------------------------------------- planning
def plan_from_text(question: str, con, subquestions: list[str] | None = None,
                   firm: tuple[str, str] | None = None) -> tuple[QueryPlan, dict]:
    """`subquestions` and `firm` come from the gate. Both are optional so the planner can
    still be driven directly, but passing them avoids re-deriving what the gate already
    worked out — and avoids the two copies disagreeing."""
    trace: dict = {"detected": {}}

    # Only some subquestions are for the tables. Planning over the whole string let the
    # document half steer the structured half: "how many shortages does Hospira have and
    # what does its CONTRACT say about TERMINATION for breach" grained on `recalls` and
    # answered a question nobody asked.
    parts = subquestions or [question]
    structured_part = " ".join(c for c in parts if structured_evidence(c))
    if structured_part:
        question = structured_part
    trace["detected"]["planned_over"] = question

    # Resolve the firm first and REMOVE it from the text used for metric scoring. A company
    # name is an entity, not a measure; leaving it in dilutes the similarity and pushed short
    # questions like "how many shortages does Hospira have" below the threshold entirely.
    hit = firm if firm is not None else find_firm(con, question)
    scoring_text = question
    if hit:
        scoring_text = re.sub(re.escape(hit[1]), " ", question, flags=re.I)

    scored = _METRICS.score(scoring_text)
    grain_scored = _GRAINS.score(scoring_text)
    trace["detected"]["metric_scores"] = [(m, round(v, 3)) for m, v in scored[:4]]
    trace["detected"]["grain_scores"] = [(g, round(v, 3)) for g, v in grain_scored[:3]]
    if not scored or max(v for _, v in scored) < _MIN_METRIC_SIM:
        raise OutOfScope(
            "Nothing in the metric catalogue matches that. Available measures include: "
            + ", ".join(list(catalog.METRICS)[:6]) + ".")

    # Pick the grain first — that is the "what are we counting" decision — then choose
    # metrics only from within it, since metrics spanning grains cannot compile together.
    grain = grain_scored[0][0] if grain_scored and grain_scored[0][1] > 0 else \
        catalog.METRICS[scored[0][0]]["grain"]
    in_grain = [(m, v) for m, v in scored if catalog.METRICS[m]["grain"] == grain]
    if not in_grain:
        grain = catalog.METRICS[scored[0][0]]["grain"]
        in_grain = [(m, v) for m, v in scored if catalog.METRICS[m]["grain"] == grain]

    eligible = [(m, v) for m, v in in_grain if _condition_met(m, question)]
    gated = [m for m, _ in in_grain if not _condition_met(m, question)]
    if gated:
        trace["detected"]["gated_conditional_metrics"] = gated

    metrics = [m for m, v in eligible if v >= max(_MIN_METRIC_SIM, eligible[0][1] * 0.75)][:3]
    # always include the grain's plain count, so "how many X" is answered by counting X
    general = _general_metric_for(grain)
    if general and general not in metrics:
        named_condition = any(metric_conditions(m) for m in metrics)
        metrics = metrics + [general] if named_condition else [general] + metrics[:2]
    if not metrics:
        raise OutOfScope(
            "Nothing in the metric catalogue matches that. Available measures include: "
            + ", ".join(list(catalog.METRICS)[:6]) + ".")
    trace["detected"]["metrics"] = metrics
    trace["detected"]["grain"] = grain

    # The head noun after "which"/"by"/"per" is the grouping the question actually asked
    # for. Similarity alone cannot tell the subject ("which FIRMS") from a modifier ("DRUG
    # shortages") because both tokens are present; word order is what distinguishes them.
    heads = _head_nouns(question)
    trace["detected"]["head_nouns"] = heads
    by_head = [d for d in catalog.DIMENSIONS
               if _dimension_names_for(d) & set(heads) and _dim_reachable(d, grain)]

    # "which firms" matches both `firm` (firms.name) and `firm_id`. They group identically,
    # so keep the human-readable one — an answer listing opaque ids helps nobody.
    by_head = _drop_redundant(by_head)
    dimensions = by_head[:2]
    # Only look for a grouping at all if the question asks for a breakdown. "How many
    # shortages does Hospira have" wants a single number; scoring dimensions by similarity
    # regardless of that produced a spurious GROUP BY status on exactly that question.
    wants_breakdown = bool(re.search(r"\bwhich\b|\bby\b|\bper\b|\beach\b|\bevery\b|"
                                     r"\btop\b|\bmost\b|\bbreak ?down\b|\bacross\b",
                                     question.lower()))
    if not dimensions and wants_breakdown:
        dimensions = [d for d, v in _DIMS.score(question)
                      if v >= 0.25 and _dim_reachable(d, grain)][:1]
    if not dimensions and wants_breakdown:
        fallback = "drug" if grain == "shortages" and re.search(
            r"\bdrugs?\b|\bmolecules?\b", question.lower()) else "firm"
        if _dim_reachable(fallback, grain):
            dimensions = [fallback]
    trace["detected"]["dimensions"] = dimensions

    filters, entities = [], []
    if hit:
        firm_id, surface = hit
        filters.append({"field": "firm_id", "op": "=", "value": firm_id})
        entities.append({"type": "firm", "id": firm_id, "surface": surface})
    trace["detected"]["filters"] = filters
    trace["entities"] = entities

    kept = [m for m in metrics if not _degenerate(m, dimensions)] or metrics[:1]
    if len(kept) != len(metrics):
        trace["detected"]["dropped_degenerate"] = [m for m in metrics if m not in kept]
    metrics = kept

    plan = QueryPlan(metrics=metrics, dimensions=dimensions, filters=filters,
                     limit=20 if dimensions else 1)
    return plan, trace


_DISTINCT_COL = re.compile(r"COUNT\(DISTINCT\s+([a-z_]+\.[a-z_]+)\s*\)", re.I)


def _degenerate(metric: str, dimensions: list[str]) -> bool:
    """COUNT(DISTINCT x) grouped BY x is always 1.

    "Which firms have the most shortages" selected `distinct_firm_count` alongside
    `shortage_count`, and grouped by firm it returned a column of 1s. The SQL states which
    column is being counted, and the plan states what it is grouped by, so the collision is
    detectable without anyone writing down that this pair is silly.
    """
    m = _DISTINCT_COL.search(catalog.METRICS[metric]["sql"])
    if not m:
        return False
    counted = m.group(1)
    counted_base = re.sub(r"_id$", "", counted.split(".")[-1])
    for d in dimensions:
        col = catalog.DIMENSIONS[d]
        if col == counted:
            return True
        # firms.name and shortages.firm_id both identify a firm
        if re.sub(r"_id$", "", col.split(".")[-1]) in (counted_base, "name") \
                and counted_base in (d, re.sub(r"_id$", "", d)):
            return True
    return False


def _drop_redundant(dims: list[str]) -> list[str]:
    """Two dimensions on the same table whose columns are an id/label pair of each other
    produce the same grouping; prefer the label."""
    out: list[str] = []
    for d in dims:
        col = catalog.DIMENSIONS[d]
        table = col.split(".")[0]
        base = re.sub(r"_id$", "", col.split(".")[-1])
        if any(catalog.DIMENSIONS[o].split(".")[0] == table
               and re.sub(r"_id$", "", catalog.DIMENSIONS[o].split(".")[-1]) in (base, "name")
               for o in out):
            continue
        out.append(d)
    # prefer a name column over an id column when both survived
    out.sort(key=lambda d: catalog.DIMENSIONS[d].endswith("_id"))
    return out


def _dim_reachable(dim: str, grain: str) -> bool:
    """Drop a dimension that cannot join to this grain rather than failing the question.

    shortages and recalls are siblings under firms, so reaching one from the other exists as
    a path but fans out. The semantic layer would refuse it — correctly — but losing a whole
    question over one stray dimension is worse than answering without it.
    """
    col = catalog.DIMENSIONS[dim]
    m = re.search(r"\b([a-z_]+)\.[a-z_]+", col)
    if not m:
        return False
    table = m.group(1)
    if table in (grain, "firms"):
        return True
    return table == "documents" and grain == "chunks"
