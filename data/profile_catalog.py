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
import re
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

# Below this many distinct values, the list is not a sample — it IS the column, and saying so
# is the difference between a model guessing "Class 1" and writing "Class I". Above it, a few
# examples still teach the SHAPE, which is what a filter needs to be well formed.
ENUM_MAX = 12
EXAMPLES = 2


def shape(value: str) -> str:
    """A value's form with the varying part generalised: `D-0001-2015` -> `D-9999-9999`.

    Digits become `9` rather than `#`, because `#` is a literal character in chunk ids
    (`CONTRACT-000088616304000010#000`) and a placeholder that collides with real data
    describes nothing.
    """
    out, run = [], 0
    for ch in value:
        if ch.isdigit():
            run += 1
            continue
        if run:
            out.append("9" * min(run, 8))
            run = 0
        out.append(ch if not ch.isalpha() else ("A" if ch.isupper() else "a"))
    if run:
        out.append("9" * min(run, 8))
    return "".join(out)


MIN_FOR_PATTERN = 5


def common_shape(values: list[str]) -> str | None:
    """The pattern the whole sample agrees on, or None — and None is the common answer.

    Two cleverer versions of this were wrong in opposite directions. Keeping characters that
    were identical at the same position produced `D-0009-2099` from consecutive rows, and
    survived a spread sample only to produce `9999xx999` where a dash met a digit: precise,
    confident, and describing nothing. The pattern is a bonus on top of `examples`, which
    already carry the literal prefix, so it is worth having only while it cannot be wrong.
    Not enough values, or any disagreement, and the column simply has no pattern.
    """
    if len(values) < MIN_FOR_PATTERN:
        return None
    shapes = {shape(v) for v in values}
    return shapes.pop() if len(shapes) == 1 else None


_DATE_FORMATS = [("YYYY-MM-DD", r"^\d{4}-\d{2}-\d{2}$"),
                 ("YYYY-MM-DDTHH:MM:SS", r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"),
                 ("YYYYMMDD", r"^\d{8}$"),
                 ("MM/DD/YYYY", r"^\d{2}/\d{2}/\d{4}$")]


def date_format(values: list[str]) -> str | None:
    """Which written form the dates take. Two feeds here disagree — shortages publish
    MM/DD/YYYY and enforcement YYYYMMDD — and ingest normalises both, so what a filter must
    match is the STORED form, not either source's."""
    for name, pat in _DATE_FORMATS:
        if values and all(re.match(pat, v) for v in values):
            return name
    return None


SAMPLE_SIZE = 40


def sample_values(con, table: str, column: str, n: int = SAMPLE_SIZE) -> list[str]:
    """A sample SPREAD across the table, deterministically.

    `LIMIT 40` returns forty consecutive rows, and consecutive rows agree about things the
    column does not: the first forty recall numbers all begin `D-0001-` and the first forty
    NDCs share a labeler prefix, so the derived pattern came out as `D-0009-2099` and
    `0024-9999` — precise, confident and wrong. Striding by rowid costs nothing and cannot
    fabricate a constant. Deterministic rather than random so the committed profile is the
    same on every rebuild.
    """
    total = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] or 1
    stride = max(1, total // n)
    rows = con.execute(
        f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL "
        f"AND rowid % ? = 0 LIMIT ?", (stride, n)).fetchall()
    if not rows:
        rows = con.execute(f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL "
                           f"LIMIT ?", (n,)).fetchall()
    return [str(r[0]) for r in rows]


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
            # The distinction that matters to a filter. `availability` holds both
            # "Unavailable" and "Unvailable" — the feed's own typo — and no model invents
            # that. Knowing the list is COMPLETE is what lets it stop guessing.
            out["complete"] = distinct <= ENUM_MAX
    elif role == "key":
        vals = sample_values(con, table, column)
        if vals:
            out["examples"] = vals[:EXAMPLES]
            pat = common_shape(vals)
            if pat:
                out["pattern"] = pat
    elif role == "date":
        rng = con.execute(
            f"SELECT MIN({column}), MAX({column}) FROM {table} "
            f"WHERE {column} IS NOT NULL").fetchone()
        if rng and rng[0]:
            out["range"] = [str(rng[0]), str(rng[1])]
            sample = sample_values(con, table, column)
            fmt = date_format(sample)
            if fmt:
                out["format"] = fmt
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
