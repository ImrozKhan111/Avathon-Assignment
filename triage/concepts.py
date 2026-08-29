"""Concept discovery — which columns hold the same KIND of thing, measured not declared.

This is level one of entity linking: before you can resolve "Hospira" to an id, you have to
know which columns could hold it. Writing that mapping by hand is the same mistake as
writing the executor boundary by hand — it drifts, and it drifts silently.

So it is derived. Two columns hold the same concept when their VALUES overlap:

    firms.firm_id  ∩  shortages.firm_id     jaccard 1.00   -> the same entity family
    firms.name     ∩  recalls.recalling_firm jaccard 0.13  -> related, weaker
    firms.name     ∩  recalls.state          jaccard 0.00  -> unrelated

Value overlap alone is not enough — two unrelated integer columns can overlap heavily by
coincidence — so name similarity is mixed in, following the same weighting a working
implementation of this already uses:

    confidence = 0.65 * value_jaccard + 0.35 * name_similarity

The output is an ENTITY FAMILY: a canonical column (the one whose table the values are
defined by) plus the member columns that reference it. That is exactly what an extracted
mention needs — type it, find its family, then resolve within the canonical column.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from . import catalog

MAX_SAMPLE = 4000          # values read per column; enough for a stable jaccard
MIN_JACCARD = 0.10         # below this the overlap is coincidence
MIN_CONFIDENCE = 0.45      # below this it goes to the review queue rather than the mapping
MIN_DISTINCT = 3           # a column with two values overlaps everything by accident

# Distinct-values-to-rows in the master table, above which a column names an ENTITY rather
# than a CATEGORY. Measured, and the gap is wide: entities land at 0.37-1.00 (generic_name
# 0.37, brand_name 0.41, firm names 1.00) and categories at 0.03-0.09 (marketing_category
# 0.03, dosage_form 0.09). The threshold sits in the middle of that gap rather than on
# either edge.
#
# It matters because a category has no id to link to. Grounding "Injection" to an NDC is not
# a weak link, it is a wrong one — the dose form is a PROPERTY of a product, not a thing
# that can be identified.
ENTITY_CARDINALITY = 0.25

_SPLIT = re.compile(r"[^a-z0-9]+")


def name_tokens(column: str) -> set[str]:
    """`recalling_firm` -> {recalling, firm}. Stemmed crudely so firm/firms agree."""
    return {t.rstrip("s") for t in _SPLIT.split(column.lower()) if t}


def name_similarity(a: str, b: str) -> float:
    ta, tb = name_tokens(a), name_tokens(b)
    return len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def confidence(value_jaccard: float, name_sim: float) -> float:
    """Values dominate, names arbitrate. Two columns full of integers can overlap by
    coincidence; two columns called `firm_id` almost never do so innocently."""
    return round(0.65 * value_jaccard + 0.35 * name_sim, 3)


@dataclass
class Member:
    table: str
    column: str
    value_jaccard: float
    name_sim: float

    @property
    def confidence(self) -> float:
        return confidence(self.value_jaccard, self.name_sim)


@dataclass
class Family:
    """One concept: a canonical column, plus every column that holds the same values."""
    canonical_table: str
    canonical_column: str
    members: list[Member] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.canonical_table}.{self.canonical_column}"

    def accepted(self, floor: float = MIN_CONFIDENCE) -> list[Member]:
        return [m for m in self.members if m.confidence >= floor]

    def pending(self, floor: float = MIN_CONFIDENCE) -> list[Member]:
        """Overlapping enough to notice, not enough to trust. The review queue."""
        return [m for m in self.members if m.confidence < floor]


def sample_values(con, table: str, column: str, limit: int = MAX_SAMPLE) -> set[str]:
    rows = con.execute(
        f"SELECT DISTINCT {column} FROM {table} "
        f"WHERE {column} IS NOT NULL AND {column} != '' LIMIT {limit}").fetchall()
    return {str(r[0]).strip().lower() for r in rows}


def candidate_columns(con) -> list[tuple[str, str, set[str]]]:
    """Text-ish columns worth comparing. Numeric measures and free prose are skipped: the
    first overlaps by arithmetic coincidence, the second never overlaps at all."""
    out = []
    for table, cols in catalog.TABLES.items():
        for column, ctype in cols.items():
            if ctype != "text":
                continue
            vals = sample_values(con, table, column)
            if len(vals) >= MIN_DISTINCT:
                out.append((table, column, vals))
    return out


def discover(con, min_jaccard: float = MIN_JACCARD) -> list[Family]:
    """Every entity family in the schema, ranked by how strongly its members cohere.

    The canonical column is chosen as the one with the MOST distinct values — the table that
    defines the entity holds every one of them, while a table that merely references it holds
    a subset. `firms.firm_id` has 1,440; `shortages.firm_id` has only the firms that had a
    shortage. That is a property of the data, not a convention to be declared.
    """
    cols = candidate_columns(con)
    pairs: dict[tuple[str, str], list[Member]] = {}
    for i, (t1, c1, v1) in enumerate(cols):
        for t2, c2, v2 in cols[i + 1:]:
            if t1 == t2 and c1 == c2:
                continue
            j = jaccard(v1, v2)
            if j < min_jaccard:
                continue
            # The larger side defines the entity; the smaller references it.
            (ct, cc, _cv), (mt, mc) = ((t1, c1, v1), (t2, c2)) if len(v1) >= len(v2) \
                else ((t2, c2, v2), (t1, c1))
            pairs.setdefault((ct, cc), []).append(
                Member(mt, mc, round(j, 3), round(name_similarity(cc, mc), 3)))

    families = [Family(t, c, sorted(ms, key=lambda m: -m.confidence))
                for (t, c), ms in pairs.items()]
    families.sort(key=lambda f: (-max((m.confidence for m in f.members), default=0), f.name))
    return families


def is_identifier(column: str) -> bool:
    return column.endswith(("_id", "_ndc", "_number"))


def master_table(con, family: "Family") -> str | None:
    """Which table DEFINES this entity, as opposed to referencing it.

    Found by uniqueness, not by name. A master table holds one row per entity, so its column
    is near-unique; a fact table repeats the same entity across many rows. `firms.name` is
    1,440 distinct across 1,440 rows; `recalls.recalling_firm` is 1,777 surfaces across
    17,897 recalls. Same values, and only one of them defines the thing.

    This is what a first attempt got wrong by grounding to whatever id sat in the same table
    — which mapped a firm name to `recalls.recall_number`, an id for a different entity
    entirely.
    """
    best, best_ratio = None, 0.0
    for table, column in [(family.canonical_table, family.canonical_column)] + \
                         [(m.table, m.column) for m in family.members]:
        row = con.execute(
            f"SELECT count(DISTINCT {column}), count(*) FROM {table} "
            f"WHERE {column} IS NOT NULL AND {column} != ''").fetchone()
        distinct, total = row[0], row[1] or 1
        ratio = distinct / total
        if ratio > best_ratio:
            best, best_ratio = table, ratio
    return best


def grounding_targets(con) -> dict[str, str]:
    """canonical column -> the id column an extracted mention should resolve to.

    The difference between linking "Hospira" to the string "Hospira, Inc., a Pfizer Company"
    and linking it to `FIRM-hospira-inc`. Only the second is an entity link; the first is a
    string that happens to match.

    A family with no id anywhere grounds to nothing, and that is a real answer — drugs have
    no canonical id in this schema, so a DRUG mention can be matched but not linked.
    """
    out: dict[str, str] = {}
    for fam in discover(con):
        if is_identifier(fam.canonical_column):
            out[fam.name] = fam.name
            continue
        table = master_table(con, fam)
        if not table or not is_entity(con, fam, table):
            continue                       # a category, or nothing defines it: no id exists
        ids = [c for c in catalog.TABLES[table] if is_identifier(c)]
        if ids:
            out[fam.name] = f"{table}.{ids[0]}"
    return out


def is_entity(con, family: "Family", table: str,
              floor: float = ENTITY_CARDINALITY) -> bool:
    """Does this family name a thing, or describe one?

    A near-key column in its master table names an entity; a low-cardinality one is a
    category. `products.dosage_form` is 32 values across 341 products — that is an attribute
    of a product, not a product.
    """
    col = (family.canonical_column if family.canonical_table == table else
           next((m.column for m in family.members if m.table == table),
                family.canonical_column))
    d, n = con.execute(f"SELECT count(DISTINCT {col}), count(*) FROM {table} "
                       f"WHERE {col} IS NOT NULL AND {col} != ''").fetchone()
    return (d / (n or 1)) >= floor
