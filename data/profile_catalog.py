"""Profile the built database into descriptive text for every table and column.

WHY THIS EXISTS. `catalog_index` ranks catalogue entries against the question, and until now
an entry's only searchable text was its own identifier: `classification` matched a question
containing the word "classification". That works for questions phrased in schema vocabulary
and fails for every other kind. Nobody asks "group by classification" — they ask "how severe
were the recalls", and the word that would have matched is `Class I`, which lives in the DATA
rather than in the schema.

So the searchable text for a column is built from what is actually in it: its distinct count,
and the values people would name. `dosage_form` becomes findable by "injection", `status` by
"ongoing", `classification` by "Class I". This is the part that cannot be derived from
`catalog.py` alone, which is why it runs at build time and its output is committed — the
prompt must not depend on a database scan at question time, and a clean clone with no DB must
still index the catalogue.

WHY NOT HAND-WRITTEN DESCRIPTIONS. 69 columns today, and the whole point of the exercise is
the case where there are 1,000. Hand-written prose for each would be the largest hand-
maintained list in the repo and would drift the moment a feed changed its vocabulary --
exactly the failure `TABLE_DESC` has a test to prevent. Profiled text cannot drift: rebuild
and it is current.

    python -m data.profile_catalog          # writes data/catalog_profile.json
"""
from __future__ import annotations
import json
import os
import sys

from triage.core import catalog, db

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "catalog_profile.json")

# How many literal values to keep per column. Enough that the vocabulary people actually use
# is present, small enough that the file stays reviewable and one wide column cannot dominate
# the index. Free-text columns get none: a sample of `reason_for_recall` is a paragraph, and
# it would swamp every other entry's term weights.
TOP_VALUES = 12
MAX_VALUE_LEN = 60


def profile_column(con, table: str, column: str, role: str) -> dict:
    qualified = f"{table}.{column}"
    try:
        distinct = con.execute(
            f"SELECT COUNT(DISTINCT {column}) FROM {table}").fetchone()[0]
        nulls = con.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {column} IS NULL").fetchone()[0]
    except Exception as e:                       # a catalogue column the DB does not have
        return {"column": qualified, "role": role, "error": str(e)}

    out = {"column": qualified, "role": role, "distinct": distinct, "nulls": nulls}

    # Values are what make a column findable by the words a person would use, so they are
    # collected for the roles where a value IS a word. A key's values are identifiers nobody
    # types, and free text is prose.
    if role in ("categorical", "flag") and 0 < distinct <= 400:
        rows = con.execute(
            f"SELECT {column}, COUNT(*) c FROM {table} WHERE {column} IS NOT NULL "
            f"GROUP BY {column} ORDER BY c DESC LIMIT {TOP_VALUES}").fetchall()
        vals = [str(r[0])[:MAX_VALUE_LEN] for r in rows if str(r[0]).strip()]
        if vals:
            out["values"] = vals
    elif role == "date":
        rng = con.execute(
            f"SELECT MIN({column}), MAX({column}) FROM {table} "
            f"WHERE {column} IS NOT NULL").fetchone()
        if rng and rng[0]:
            out["range"] = [str(rng[0]), str(rng[1])]
    elif role in ("additive", "ordinal"):
        rng = con.execute(
            f"SELECT MIN({column}), MAX({column}) FROM {table} "
            f"WHERE {column} IS NOT NULL").fetchone()
        if rng and rng[0] is not None:
            out["range"] = [rng[0], rng[1]]
    return out


def build() -> dict:
    con = db.connect()
    tables = {}
    for table, columns in catalog.TABLES.items():
        rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        tables[table] = {
            "rows": rows,
            "desc": catalog.TABLE_DESC.get(table, ""),
            "columns": [profile_column(con, table, c,
                                       catalog.role(f"{table}.{c}") or "categorical")
                        for c in columns],
        }
    con.close()
    return {"tables": tables}


def search_text(profile: dict, qualified: str) -> str:
    """The text an index entry for this column is matched against.

    Identifier + table subject + role + literal values, in that order. The identifier alone is
    what the index used before and it is kept, not replaced: a question that DOES speak schema
    vocabulary should still match exactly, and profiled values are added reach, not a
    substitute for it.
    """
    table, _, column = qualified.partition(".")
    t = profile.get("tables", {}).get(table, {})
    col = next((c for c in t.get("columns", []) if c["column"] == qualified), {})
    parts = [column.replace("_", " "), table, t.get("desc", ""), col.get("role", "")]
    parts += [str(v) for v in col.get("values", [])]
    if "range" in col:
        parts += [str(v) for v in col["range"]]
    return " ".join(p for p in parts if p)


def main() -> int:
    profile = build()
    with open(OUT, "w") as f:
        json.dump(profile, f, indent=1, sort_keys=True)
    cols = sum(len(t["columns"]) for t in profile["tables"].values())
    valued = sum(1 for t in profile["tables"].values()
                 for c in t["columns"] if c.get("values"))
    print(f"  profile    {cols:>6} columns across {len(profile['tables'])} tables "
          f"({valued} carry sample values) -> {os.path.relpath(OUT, os.path.dirname(HERE))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
