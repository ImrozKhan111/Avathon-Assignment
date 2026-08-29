"""The governed catalogue — single source of truth for what can be asked of the structured side.

This is the deterministic layer the whole "no LLM writes SQL" argument rests on. The model may
only fill a typed plan that references **names defined here**; the compiler turns those names
into SQL. Four things make it up:

  * TABLES / COLUMNS  — the schema, with column types (for filter-type checking).
  * FKS               — foreign-key edges with cardinality (child = many side). Drives both
                        join-path reachability AND fan-out detection.
  * METRICS / DIMENSIONS — the governed measures and grouping columns. A metric declares the
                        table it aggregates over (its GRAIN), which is what makes fan-out
                        detectable: aggregating a grain over a 1:many join double-counts.
  * ROLES             — what each column may be aggregated INTO, which is what lets a measure
                        be composed at runtime without the catalogue losing its vouching.

THE DEFINITIONS LIVE IN `catalog/catalog.yaml`. Data, not code, for the same reason the
prompts are: this is what a domain expert edits and an engineer should not have to. This
module loads that file and derives what IS derivable — the qualified column for each
dimension, column roles from type and naming convention, the set of schema columns — so the
file holds decisions and this holds consequences.

Nothing here carries a pre-resolved `recalls.status` string. A dimension names its table and
its column separately, which means it CANNOT resolve to another table, and means the loader
can check that the column exists at all: a typo is an ImportError with the offending name in
it, rather than a dimension that quietly matches nothing.

The schema is real FDA/SEC data, and that changes one thing structurally: `shortages` and
`recalls` are siblings, both children of `firms`, with no edge between them. That is not a
modelling oversight — the two feeds genuinely share no key beyond the firm. So a question like
"average recall class for drugs in shortage" has no join path, and the reachability check
refuses it instead of inventing a cross join. Answering that class of question requires two
plans and a comparison, which is exactly the honest shape of the underlying data.
"""
from __future__ import annotations
import os
import re

import yaml

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "catalog", "catalog.yaml")

with open(_PATH) as _f:
    _DOC = yaml.safe_load(_f)

# ---- schema: table -> {column: type} ------------------------------------------------------
TABLES: dict[str, dict[str, str]] = {t: dict(v["columns"]) for t, v in _DOC["tables"].items()}

# ---- what each table is, in one line ------------------------------------------------------
# The planner is told what the SQL executor can answer, and that description has to come from
# somewhere. It used to be hand-written prose in the planner's prompt and it drifted: a whole
# grain existed with a metric nobody had told the planner about, so questions about it were
# never routed to SQL at all. It lives beside the schema because a table's subject is schema
# knowledge, and cannot be derived from column names without writing worse English than a
# person would.
TABLE_DESC: dict[str, str] = {t: v.get("desc", "") for t, v in _DOC["tables"].items()}

# ---- row bounds ---------------------------------------------------------------------------
# Every compiled query carries a LIMIT; there is no unbounded read. DEFAULT is what a plan
# gets when it does not say, and MAX is the ceiling a plan cannot raise — a model asking for
# 99999 is clamped rather than refused, because the number it wanted was "all of them" and the
# honest response is as many as we will return, not an error.
DEFAULT_LIMIT: int = _DOC["limits"]["default"]
MAX_LIMIT: int = _DOC["limits"]["max"]

# ---- foreign keys: child (MANY side) references parent (ONE side) --------------------------
# Cardinality is the whole point: stepping from a parent(one) into a child(many) multiplies
# rows → that is fan-out.
FKS = [{"child": fk["child"], "parent": fk["parent"], "on": tuple(fk["on"])}
       for fk in _DOC["foreign_keys"]]

SCHEMA_COLUMNS: set[str] = {f"{t}.{c}" for t, cols in TABLES.items() for c in cols}


def _resolve(name: str, spec: dict, kind: str) -> str:
    """`{table: recalls, column: status}` -> `recalls.status`.

    The qualified string is a CONSEQUENCE of the declaration, never the declaration itself.
    Writing it out invited two failures that this cannot have: a name resolving to a table it
    was never meant for, and a column that does not exist going unnoticed because nothing ever
    compared it against the schema.
    """
    table = spec.get("table")
    if table not in TABLES:
        raise ValueError(f"{kind} {name!r} names unknown table {table!r}")
    if "expr" in spec:
        # A SQL expression over that table's columns — `substr(initial_posting_date, 1, 4)`.
        # Qualified here so the compiler still sees one shape, and so an expression cannot
        # silently reach a column on some other table.
        return re.sub(r"\b([a-z_]+)\b(?=\s*[,)])", rf"{table}.\1", spec["expr"], count=1)
    column = spec.get("column")
    if f"{table}.{column}" not in SCHEMA_COLUMNS:
        raise ValueError(f"{kind} {name!r} names unknown column {table}.{column}")
    return f"{table}.{column}"


# ---- metrics: governed measures. `grain` = the table whose rows the aggregate ranges over. -
# Only the ones a person would say out loud are declared. Everything else is composed at
# runtime from a column and an aggregate — see ROLES — because pre-naming a measure per column
# is what stops scaling first.
METRICS: dict[str, dict] = {n: dict(m) for n, m in _DOC["metrics"].items()}

# ---- dimensions: legal GROUP BY columns ---------------------------------------------------
# An ALLOWLIST, not the schema: 22 of 69 columns, because grouping by `reason_for_recall`
# returns one row per recall and still looks like an answer.
DIMENSIONS: dict[str, str] = {n: _resolve(n, spec, "dimension")
                              for n, spec in _DOC["dimensions"].items()}

# Dimensions holding the RAW text a feed published rather than a resolved entity. Grouping by
# one splits a company across several rows and ranks every piece too low.
RAW_ENTITY_DIMENSIONS: set[str] = {n for n, spec in _DOC["dimensions"].items()
                                   if spec.get("raw_entity")}

# ---- filters: legal WHERE columns ---------------------------------------------------------
FILTERS: dict[str, str] = {n: _resolve(n, spec, "filter")
                           for n, spec in _DOC["filters"].items()}

# ---- column roles: what a column may be AGGREGATED into -----------------------------------
# What the closed metric list bought was that the catalogue VOUCHED for every measure. A raw
# {agg, column} pair loses that — SUM(firms.firm_id) is valid SQL and means nothing — so the
# role restores it, and an unsound pair is a validation error with the same standing as a
# hallucinated metric name.
#
#   key         an identifier. Countable, never summable.
#   categorical a bounded label. Count and count-distinct only.
#   additive    a real quantity. The only role SUM is defined for.
#   flag        0/1. SUM counts the ones, AVG is the rate — both meaningful.
#   date        orderable, not summable.
#   text        free prose. Countable only; DISTINCT over it is a cost with no meaning.
#
# DERIVED rather than listed, because the rule is genuinely mechanical: the type decides it.
# The three name sets in the YAML are the exceptions a type cannot express — an int that is a
# flag, a text column that is an identifier, prose that should never be grouped.
_ROLE_SETS = _DOC["roles"]
_KEYS = set(_ROLE_SETS["keys"])
_FLAGS = set(_ROLE_SETS["flags"])
_FREE_TEXT = set(_ROLE_SETS["free_text"])

ROLES: dict[str, str] = {}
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
ROLES.update(_ROLE_SETS.get("overrides", {}))

# Which aggregate each role admits. Absence is a refusal, not a default.
AGG_ROLES: dict[str, set[str]] = {a: set(r) for a, r in _DOC["agg_roles"].items()}
AGGS = tuple(sorted(AGG_ROLES))

_TABLE_REF = re.compile(r"\b([a-z_]+)\.[a-z_]+", re.I)


def measure_columns() -> list[str]:
    """Qualified `table.column` names a measure may aggregate. Qualified because `firm_id`
    exists in five tables and a bare name cannot say which."""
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


def metric_tables(name: str) -> set[str]:
    """Tables a metric's SQL actually reads. With `metric_counts_rows`, this is what makes a
    1:many join decidable instead of always-refused: an aggregate over the fanned-out table's
    own columns survives the duplication, `COUNT(*)` does not."""
    return set(_TABLE_REF.findall(METRICS[name]["sql"]))


def metric_counts_rows(name: str) -> bool:
    return "count(*)" in METRICS[name]["sql"].lower().replace(" ", "")


def metric_names() -> list[str]:
    return list(METRICS)


def dimension_names() -> list[str]:
    return list(DIMENSIONS)


def filter_names() -> list[str]:
    return list(FILTERS)


def column_type(table_col: str) -> str | None:
    """Type of a catalogue-resolved column. Dimension expressions (substr(...)) are not plain
    columns and have no declared type; callers treat None as 'unchecked'."""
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
