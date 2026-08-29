"""The governed catalogue — single source of truth for what can be asked of the structured side.

This is the deterministic layer the whole "no LLM writes SQL" argument rests on. The model may
only fill a typed plan that references **names defined here**; the compiler turns those names
into SQL. Four things live here:

  * TABLES / COLUMNS  — the schema, with column types (for filter-type checking).
  * FKS               — foreign-key edges with cardinality (child = many side). Drives both
                        join-path reachability AND fan-out detection.
  * METRICS / DIMENSIONS — the governed measures and grouping columns. A metric declares the
                        table it aggregates over (its GRAIN), which is what makes fan-out
                        detectable: aggregating a grain over a 1:many join double-counts.

The schema is now real FDA/SEC data, and that changes one thing structurally: `shortages` and
`recalls` are siblings, both children of `firms`, with no edge between them. That is not a
modelling oversight — the two feeds genuinely share no key beyond the firm. So a question like
"average recall class for drugs in shortage" has no join path, and the reachability check
refuses it instead of inventing a cross join. Answering that class of question requires two
plans and a comparison, which is exactly the honest shape of the underlying data.
"""
from __future__ import annotations
import re

# ---- schema: table -> {column: type} ------------------------------------------------------
TABLES: dict[str, dict[str, str]] = {
    "firms": {"firm_id": "text", "name": "text", "norm_name": "text", "parent": "text",
              "n_aliases": "int", "is_registrant": "int", "cik": "text"},
    "shortages": {"shortage_id": "text", "firm_id": "text", "company_name": "text",
                  "generic_name": "text", "norm_drug": "text", "dosage_form": "text",
                  "presentation": "text", "status": "text", "availability": "text",
                  "shortage_reason": "text", "therapeutic_category": "text",
                  "package_ndc": "text", "labeler_code": "text",
                  "initial_posting_date": "date", "update_date": "date",
                  "update_type": "text"},
    "recalls": {"recall_number": "text", "firm_id": "text", "recalling_firm": "text",
                "classification": "text", "status": "text", "reason_for_recall": "text",
                "product_description": "text", "norm_drug": "text",
                "distribution_pattern": "text", "voluntary_mandated": "text",
                "product_quantity": "text", "city": "text", "state": "text",
                "country": "text", "recall_initiation_date": "date",
                "center_classification_date": "date", "termination_date": "date",
                "report_date": "date"},
    "products": {"product_ndc": "text", "firm_id": "text", "labeler_name": "text",
                 "labeler_code": "text", "generic_name": "text", "norm_drug": "text",
                 "brand_name": "text", "dosage_form": "text", "route": "text",
                 "marketing_category": "text", "product_type": "text",
                 "marketing_start_date": "date"},
    "documents": {"doc_id": "text", "doc_type": "text", "title": "text", "firm_id": "text",
                  "registrant": "text", "cik": "text", "file_date": "date",
                  "source_url": "text", "n_words": "int", "n_chunks": "int"},
    "chunks": {"chunk_id": "text", "doc_id": "text", "ord": "int", "heading": "text",
               "text": "text", "n_words": "int"},
}

# ---- what each table is, in one line ------------------------------------------------------
# The planner is told what the SQL executor can answer, and that description has to come from
# somewhere. It used to be hand-written prose in the planner's prompt, and it drifted: a whole
# grain (`chunks`) existed with a metric nobody had told the planner about, so questions about
# it were never routed to SQL at all.
#
# Declared here, beside the schema, because a table's subject is schema knowledge and cannot
# be derived from its column names without writing worse English than a person would. A test
# fails if a table has no description, so adding one to TABLES forces adding one here — which
# is the structural version of "do not let these two drift".
TABLE_DESC: dict[str, str] = {
    "firms":     "pharmaceutical companies, resolved from the many spellings the feeds publish",
    "shortages": "FDA drug shortage records — what is short, why, and whether it is resolved",
    "recalls":   "FDA enforcement/recall events, with severity classification and status",
    "products":  "marketed drug listings at NDC level — dose form, route, marketing category",
    "documents": "source documents: supply agreements and 10-K supply-risk disclosures",
    "chunks":    "the retrievable passages those documents were split into",
}

# ---- row bounds ---------------------------------------------------------------------------
# Every compiled query carries a LIMIT; there is no unbounded read. DEFAULT is what a plan
# gets when it does not say, and MAX is the ceiling a plan cannot raise -- a model asking for
# 99999 is clamped rather than refused, because the number it wanted was "all of them" and
# the honest response is as many as we will return, not an error.
#
# Defined once. These were two magic 1000s, in `plan.py` and in the wire model's clamp, which
# is exactly the shape of thing that drifts apart and then disagrees about what is legal.
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000

# ---- foreign keys: child (MANY side) references parent (ONE side) --------------------------
# cardinality is the whole point: stepping from a parent(one) into a child(many) multiplies
# rows → that is fan-out.
FKS = [
    {"child": "shortages", "parent": "firms", "on": ("firm_id", "firm_id")},
    {"child": "recalls",   "parent": "firms", "on": ("firm_id", "firm_id")},
    {"child": "products",  "parent": "firms", "on": ("firm_id", "firm_id")},
    {"child": "documents", "parent": "firms", "on": ("firm_id", "firm_id")},
    {"child": "chunks",    "parent": "documents", "on": ("doc_id", "doc_id")},
]

# ---- metrics: governed measures. `grain` = the table whose rows the aggregate ranges over. -
# Every metric is expressed so that NULLs behave: COUNT(col) skips them, and the derived
# rates use SUM(CASE ...) rather than AVG over a column that may be NULL.
METRICS: dict[str, dict] = {
    # --- shortages ---
    "shortage_count": {"grain": "shortages", "sql": "COUNT(*)",
                       "desc": "number of shortage records"},
    "current_shortage_count": {"grain": "shortages",
                       "sql": "SUM(CASE WHEN shortages.status = 'Current' THEN 1 ELSE 0 END)",
                       "desc": "shortage records still open (status = Current)"},
    "avg_shortage_days": {"grain": "shortages",
                       "sql": "AVG(julianday(shortages.update_date) - "
                              "julianday(shortages.initial_posting_date))",
                       "desc": "average days between first posting and latest update"},
    "reason_given_rate": {"grain": "shortages",
                       "sql": "AVG(CASE WHEN shortages.shortage_reason IS NOT NULL THEN 1.0 ELSE 0.0 END)",
                       "desc": "fraction of shortage records where FDA published a reason"},
    # --- recalls ---
    "recall_count": {"grain": "recalls", "sql": "COUNT(*)",
                       "desc": "number of recall events"},
    "class_i_recall_count": {"grain": "recalls",
                       "sql": "SUM(CASE WHEN recalls.classification = 'Class I' THEN 1 ELSE 0 END)",
                       "desc": "Class I recalls — reasonable probability of serious harm"},
    "avg_recall_days_open": {"grain": "recalls",
                       "sql": "AVG(julianday(recalls.termination_date) - "
                              "julianday(recalls.recall_initiation_date))",
                       "desc": "average days from recall initiation to termination"},
}


# ---- column roles: what a column may be AGGREGATED into -----------------------------------
# The declared metrics above are the ones a person would name in a meeting. Everything else a
# question might count is composed at runtime from a column and an aggregate, which is the
# only thing that scales: 21 hand-declared metrics was already most of them spelled twice, and
# a warehouse of 100 tables cannot pre-name a measure per column.
#
# What the closed metric list bought was that the catalogue VOUCHED for every measure. A raw
# {agg, column} pair loses that -- SUM(firms.firm_id) is valid SQL and means nothing -- so the
# role restores it. The pair is checked against the matrix below, and an unsound combination
# is a validation error with the same standing as a hallucinated metric name.
#
#   key         an identifier. Countable, never summable.
#   categorical a bounded label. Count and count-distinct only.
#   additive    a real quantity. The only role SUM is defined for.
#   flag        0/1. SUM counts the ones, AVG is the rate — both meaningful.
#   date        orderable, not summable.
#   text        free prose. Countable only; DISTINCT over it is a cost with no meaning.
ROLES: dict[str, str] = {}
_KEYS = {"firm_id", "shortage_id", "recall_number", "product_ndc", "doc_id", "chunk_id",
         "cik", "labeler_code", "package_ndc"}
_FREE_TEXT = {"reason_for_recall", "product_description", "text", "title", "source_url",
              "distribution_pattern", "presentation", "product_quantity"}
_FLAGS = {"is_registrant"}
for _t, _cols in TABLES.items():
    for _c, _ty in _cols.items():
        if _c in _KEYS:
            _role = "key"
        elif _c in _FLAGS:
            _role = "flag"
        elif _c in _FREE_TEXT:
            _role = "text"
        elif _ty == "date":
            _role = "date"
        elif _ty == "int":
            _role = "additive"
        else:
            _role = "categorical"
        ROLES[f"{_t}.{_c}"] = _role

# `ord` is a position within a document, not a quantity — summing it is meaningless.
ROLES["chunks.ord"] = "ordinal"

# Which aggregate each role admits. Absence is a refusal, not a default.
AGG_ROLES: dict[str, set[str]] = {
    "count":          {"key", "categorical", "additive", "flag", "date", "text", "ordinal"},
    "count_distinct": {"key", "categorical", "additive", "flag", "date", "ordinal"},
    "sum":            {"additive", "flag"},
    "avg":            {"additive", "flag"},
    "min":            {"additive", "flag", "date", "ordinal"},
    "max":            {"additive", "flag", "date", "ordinal"},
}
AGGS = tuple(sorted(AGG_ROLES))


def measure_columns() -> list[str]:
    """Qualified `table.column` names a measure may aggregate. Qualified because `firm_id`
    exists in four tables and a bare name cannot say which."""
    return sorted(ROLES)


def role(table_col: str) -> str | None:
    return ROLES.get(table_col)


def agg_allowed(agg: str, table_col: str) -> bool:
    return role(table_col) in AGG_ROLES.get(agg, set())


def measure_alias(agg: str, table_col: str | None) -> str:
    """The SELECT alias, derived so the same measure always renders the same name (golden
    tests) and so ORDER BY can refer to it."""
    if not table_col:
        return "row_count"
    return f"{agg}_{table_col.split('.', 1)[1]}"


# Tables a metric's SQL actually reads, and whether it counts ROWS rather than a column.
# Both are what make a 1:many join decidable instead of always-refused: an aggregate over
# the fanned-out table's own columns survives the duplication, `COUNT(*)` does not.
_TABLE_REF = re.compile(r"\b([a-z_]+)\.[a-z_]+", re.I)


def metric_tables(name: str) -> set[str]:
    return set(_TABLE_REF.findall(METRICS[name]["sql"]))


def metric_counts_rows(name: str) -> bool:
    return "count(*)" in METRICS[name]["sql"].lower().replace(" ", "")

# ---- dimensions: safe grouping columns (name -> table.column or SQL expression) ------------
DIMENSIONS: dict[str, str] = {
    "firm": "firms.name",
    "firm_id": "firms.firm_id",
    "parent": "firms.parent",
    "is_registrant": "firms.is_registrant",
    # shortages
    "status": "shortages.status",
    "therapeutic_category": "shortages.therapeutic_category",
    "dosage_form": "shortages.dosage_form",
    "drug": "shortages.norm_drug",
    "generic_name": "shortages.generic_name",
    "shortage_reason": "shortages.shortage_reason",
    "posting_year": "substr(shortages.initial_posting_date, 1, 4)",
    # recalls
    "classification": "recalls.classification",
    "recall_status": "recalls.status",
    "recall_firm": "recalls.recalling_firm",
    "state": "recalls.state",
    "country": "recalls.country",
    "recall_year": "substr(recalls.recall_initiation_date, 1, 4)",
    "voluntary_mandated": "recalls.voluntary_mandated",
    # products / documents
    "product_type": "products.product_type",
    "marketing_category": "products.marketing_category",
    "doc_type": "documents.doc_type",
    "registrant": "documents.registrant",
}

# Dimensions holding the RAW firm text a feed published, duplicating what entity resolution
# already produced on `firms`. Grouping by one of these splits a single company across its
# spellings — 1,777 observed surfaces collapse into 1,440 firms, and 218 firms had more than
# one — so each piece ranks too low and the breakdown is quietly wrong.
#
# Declared rather than derived, and deliberately so: this is a fact about THIS schema (which
# two columns duplicate `firms.name`), not a vocabulary learned from data. It belongs beside
# the rest of the schema, and it is short because the schema is.
RAW_ENTITY_DIMENSIONS: set[str] = {"recall_firm", "registrant"}

# ---- filterable columns (name -> table.column) --------------------------------------------
# resolved to a real column; the compiler parameterises every value (no injection).
FILTERS: dict[str, str] = {
    "firm": "firms.name",
    "firm_id": "firms.firm_id",
    "firm_norm": "firms.norm_name",
    "parent": "firms.parent",
    "is_registrant": "firms.is_registrant",
    # shortages
    "status": "shortages.status",
    "drug": "shortages.norm_drug",
    "generic_name": "shortages.generic_name",
    "dosage_form": "shortages.dosage_form",
    "therapeutic_category": "shortages.therapeutic_category",
    "shortage_reason": "shortages.shortage_reason",
    "posting_date": "shortages.initial_posting_date",
    "update_date": "shortages.update_date",
    # recalls
    "classification": "recalls.classification",
    "recall_status": "recalls.status",
    "recall_firm": "recalls.recalling_firm",
    "recall_reason": "recalls.reason_for_recall",
    "recall_drug": "recalls.norm_drug",
    "state": "recalls.state",
    "country": "recalls.country",
    "recall_date": "recalls.recall_initiation_date",
    "termination_date": "recalls.termination_date",
    # products / documents
    "product_type": "products.product_type",
    "marketing_category": "products.marketing_category",
    "labeler_code": "products.labeler_code",
    "doc_type": "documents.doc_type",
    "registrant": "documents.registrant",
    "cik": "documents.cik",
}

# every column name used anywhere, flat, for the "does this column exist" semantic check
SCHEMA_COLUMNS: set[str] = {f"{t}.{c}" for t, cols in TABLES.items() for c in cols}


def metric_names() -> list[str]:
    return list(METRICS.keys())


def dimension_names() -> list[str]:
    return list(DIMENSIONS.keys())


def filter_names() -> list[str]:
    return list(FILTERS.keys())


def column_type(table_col: str) -> str | None:
    """Type of a catalogue-resolved column. Dimension expressions (substr(...)) are not
    plain columns and have no declared type; callers treat None as 'unchecked'."""
    if "." not in table_col or "(" in table_col:
        return None
    t, c = table_col.split(".", 1)
    return TABLES.get(t, {}).get(c)


def near(name: str, universe: list[str], n: int = 3) -> list[str]:
    """Nearest valid names for a repair hint fed back into a retry (turns an error into an
    instruction). Cheap: character-overlap ranking, no dependency."""
    def score(a: str, b: str) -> float:
        sa, sb = set(a.lower()), set(b.lower())
        return len(sa & sb) / (len(sa | sb) or 1)
    return sorted(universe, key=lambda u: -score(name, u))[:n]
