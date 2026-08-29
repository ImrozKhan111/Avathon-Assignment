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
    "resolved_shortage_count": {"grain": "shortages",
                       "sql": "SUM(CASE WHEN shortages.status = 'Resolved' THEN 1 ELSE 0 END)",
                       "desc": "shortage records FDA has marked resolved"},
    "discontinued_count": {"grain": "shortages",
                       "sql": "SUM(CASE WHEN shortages.status LIKE '%iscontinu%' THEN 1 ELSE 0 END)",
                       "desc": "shortage records where the product is being discontinued"},
    "distinct_drug_count": {"grain": "shortages", "sql": "COUNT(DISTINCT shortages.norm_drug)",
                       "desc": "distinct molecules in shortage (dose form ignored)"},
    "distinct_firm_count": {"grain": "shortages", "sql": "COUNT(DISTINCT shortages.firm_id)",
                       "desc": "distinct firms reporting a shortage"},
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
    "ongoing_recall_count": {"grain": "recalls",
                       "sql": "SUM(CASE WHEN recalls.status = 'Ongoing' THEN 1 ELSE 0 END)",
                       "desc": "recalls not yet terminated"},
    "avg_recall_days_open": {"grain": "recalls",
                       "sql": "AVG(julianday(recalls.termination_date) - "
                              "julianday(recalls.recall_initiation_date))",
                       "desc": "average days from recall initiation to termination"},
    "distinct_recall_firm_count": {"grain": "recalls",
                       "sql": "COUNT(DISTINCT recalls.firm_id)",
                       "desc": "distinct firms with a recall"},
    # --- products / firms / documents ---
    "product_count": {"grain": "products", "sql": "COUNT(*)",
                       "desc": "number of marketed product listings (NDC level)"},
    "firm_count": {"grain": "firms", "sql": "COUNT(*)",
                       "desc": "number of distinct resolved firms"},
    "alias_count": {"grain": "firms", "sql": "SUM(firms.n_aliases)",
                       "desc": "total distinct name surface forms collapsed into firms"},
    "document_count": {"grain": "documents", "sql": "COUNT(*)",
                       "desc": "number of source documents"},
    "document_words": {"grain": "documents", "sql": "SUM(documents.n_words)",
                       "desc": "total words across source documents"},
    "chunk_count": {"grain": "chunks", "sql": "COUNT(*)",
                       "desc": "number of retrievable text chunks"},
    # --- child counts measured AT THE FIRM grain -------------------------------------------
    # Every metric above ranges over its own table, which cannot express "every firm, with
    # its recall count, including the firms that have none" — starting FROM recalls can only
    # ever produce firms that have one. These start FROM firms and reach out, so a firm with
    # no recalls is still a row. That is a 1:many step, which is exactly what the fan-out
    # check refuses in general; it is safe HERE because the measure counts a recalls column
    # rather than rows, so the duplication the join creates is the thing being counted, and
    # a firm with no match contributes a NULL that COUNT skips -- 0, not 1.
    "firm_recall_count": {"grain": "firms", "sql": "COUNT(recalls.recall_number)",
                       "extra_joins": [{"table": "recalls", "to_many": True,
                                        "on": ["recalls.firm_id = firms.firm_id"]}],
                       "desc": "recalls per firm INCLUDING firms with none (0); use only when the question asks for every/all firms or for firms with no recalls"},
    "firm_shortage_count": {"grain": "firms", "sql": "COUNT(shortages.shortage_id)",
                       "extra_joins": [{"table": "shortages", "to_many": True,
                                        "on": ["shortages.firm_id = firms.firm_id"]}],
                       "desc": "shortages per firm INCLUDING firms with none (0); use only when the question asks for every/all firms or for firms with no shortages"},
}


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
