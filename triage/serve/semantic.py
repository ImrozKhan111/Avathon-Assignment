"""The four semantic checks — schema validity cannot catch these, and they are where confident
wrong numbers come from.

  1. join-path reachability — a path must exist through the FK graph; no path ⇒ incoherent,
     fail rather than guess a cross join.
  2. FAN-OUT — aggregating a grain across a 1:many join double-counts. The query runs, returns a
     number, and the number is wrong. Almost nobody checks this. It's the money bug.
  3. filter-type compatibility — don't compare a date/int column to a supplier name.
  4. citation existence — every cited chunk id must be in what was actually retrieved
     (a set-membership test; no model call). Lives here so both analysts share one rule.

Also builds the join plan the compiler renders, since reachability and fan-out both need it.
"""
from __future__ import annotations
import re
from collections import deque

from ..core import catalog
from ..core.errors import NoJoinPathError, FanoutError, FilterTypeError, SemanticError


def _table_of(table_col: str) -> str:
    """The table a catalogue entry resolves to.

    Most entries are plain `table.column`, but a dimension may be an expression
    (`substr(shortages.initial_posting_date, 1, 4)`) so that a derived grouping like
    posting_year needs no extra column in the schema. Splitting naively on the first dot
    would yield "substr(shortages" and make the table unreachable, so pull the first
    qualified reference out of the expression instead."""
    if "(" in table_col:
        m = re.search(r"\b([a-z_]+)\.[a-z_]+", table_col)
        if not m:
            raise SemanticError(f"cannot determine table for expression {table_col!r}")
        return m.group(1)
    return table_col.split(".", 1)[0]


def _adjacency() -> dict[str, list[tuple[str, dict]]]:
    """Undirected FK adjacency; each edge carries which side is MANY (the fan-out signal)."""
    adj: dict[str, list[tuple[str, dict]]] = {t: [] for t in catalog.TABLES}
    for fk in catalog.FKS:
        child, parent = fk["child"], fk["parent"]
        cc, pc = fk["on"]
        on = f"{child}.{cc} = {parent}.{pc}"
        edge = {"many": child, "one": parent, "on": on}
        adj[child].append((parent, edge))
        adj[parent].append((child, edge))
    return adj


def _grain(plan) -> str:
    """The table the aggregates range over.

    Usually derivable: a declared metric names its grain, and a composed measure's column
    belongs to exactly one table. It is stated explicitly only for the case derivation cannot
    reach — counting a CHILD from a PARENT grain, the shape behind "every firm and its recall
    count, including the firms with none". Starting FROM recalls can only ever produce firms
    that have one, so the grain has to be sayable.
    """
    explicit = getattr(plan, "grain", "") or ""
    grains = {catalog.METRICS[m]["grain"] for m in plan.metric_strs()}
    grains |= {m.table for m in getattr(plan, "measures", []) if m.table}

    if explicit:
        return explicit
    if len(grains) > 1:
        raise SemanticError(
            f"metrics span multiple grains {sorted(grains)} — cannot combine safely in one query; "
            "split into separate steps", grains=sorted(grains))
    if not grains:
        # COUNT(*) on its own names no table, so nothing says rows of WHAT.
        raise SemanticError(
            "this plan counts rows but does not say rows of WHAT; set `grain` to the table",
            grains=sorted(catalog.TABLES))
    return next(iter(grains))


def _distinct_alternative(grain: str, many_tables: list[str]) -> list[str]:
    """A composed measure that answers the same question WITHOUT double-counting.

    Fan-out happens when a plan counts a parent while grouping by a child column: counting
    firms by shortage `status` counts Hospira once per shortage. Two measures fix it, and the
    question decides which, so both are offered — count-distinct of the parent key from the
    child grain ("how many firms have one"), or count of a child key from the parent grain
    ("how many each firm has").

    Refusing while a correct plan exists is a worse failure than the double-count: the user is
    told no, the model cannot recover, and the data was there all along.
    """
    alts = []
    for t in many_tables:
        for fk in catalog.FKS:
            if fk["child"] != t or fk["parent"] != grain:
                continue
            child_fk = f"{t}.{fk['on'][0]}"
            alts.append(f'{{"agg":"count","column":"{child_fk}","distinct":true}} with grain {t}')
            key = next((c for c, r in catalog.ROLES.items()
                        if c.startswith(f"{t}.") and r == "key" and c != child_fk), None)
            if key:
                alts.append(f'{{"agg":"count","column":"{key}"}} with grain {grain}')
    return alts


def _survives_fanout(plan, many_tables: list[str]) -> bool:
    """Whether every metric still means what it says once the join has duplicated rows.

    Fan-out is not universally wrong — it is wrong for aggregates anchored to the grain. Once
    the join has fanned firms out to one row per recall, the rows ARE recall rows, so
    `COUNT(recalls.recall_number)` counts recalls exactly once each and a firm with no recall
    contributes a NULL that COUNT skips: 0, not 1. `COUNT(*)` over the same shape counts
    firm-recall pairs and reports 1,624 firms where there are 1,440.

    So the test is mechanical: no metric may count ROWS, and every table a metric reads must
    be one of the fanned-out tables. An aggregate touching the grain's own columns (SUM of
    `firms.n_aliases`) is multiplied by the row count and is refused.

    Refusing outright was the safe approximation. It also made "every firm and its recall
    count, including the zeros" inexpressible — a question the data answers fine.
    """
    if not many_tables:
        return True
    many = set(many_tables)
    for m in plan.metric_strs():
        if catalog.metric_counts_rows(m):
            return False
        tables = catalog.metric_tables(m)
        if not tables or not tables <= many:
            return False
    for ms in getattr(plan, "measures", []):
        # COUNT(*) over a fanned shape counts PAIRS, exactly as for a declared metric. A
        # column aggregate is safe when the column lives on the fanned-out side, because
        # there the duplicated rows ARE the rows being measured.
        if not ms.table or ms.table not in many:
            return False
    return True


def build_join_plan(plan) -> dict:
    """Resolve the FROM grain + the JOIN steps needed to reach every dimension/filter/metric
    table. Runs checks 1 and 2. Returns {grain, steps:[{table,on,to_many}], fanout:[...]}.
    steps are in an order safe to render (each connects to an already-joined table)."""
    grain = _grain(plan)

    # forced joins declared by metrics (e.g. compound-key unit_price) take precedence
    forced, forced_tables = [], set()
    for m in plan.metric_strs():
        for ej in catalog.METRICS[m].get("extra_joins", []):
            if ej["table"] in forced_tables:
                continue
            forced.append({"table": ej["table"], "on": " AND ".join(ej["on"]),
                           "to_many": ej["to_many"]})
            forced_tables.add(ej["table"])

    required = {grain} | forced_tables
    # A composed measure names its own table, and that table has to be reached like any other.
    # Declared metrics never needed this — their grain WAS the table — so the requirement set
    # was built from dimensions and filters alone.
    for ms in getattr(plan, "measures", []):
        if ms.table:
            required.add(ms.table)
    for d in plan.dimensions:
        required.add(_table_of(catalog.DIMENSIONS[d]))
    for f in plan.filters:
        required.add(_table_of(catalog.FILTERS[f.field]))

    # BFS over the FK graph from grain; forced tables are treated as already reached
    adj = _adjacency()
    reached = {grain: None} | {t: None for t in forced_tables}
    via: dict[str, dict] = {}
    order: list[str] = []
    dq = deque([grain, *forced_tables])
    while dq:
        u = dq.popleft()
        for v, edge in adj.get(u, []):
            if v in reached:
                continue
            reached[v] = u
            via[v] = edge
            order.append(v)
            dq.append(v)

    unreachable = [t for t in required if t not in reached]
    if unreachable:
        raise NoJoinPathError(
            f"cannot relate {unreachable} to {grain} through the schema", grain=grain,
            unreachable=unreachable)

    # collect the tables actually needed (required + bridges on their paths to grain)
    needed = set(forced_tables)
    for t in required:
        cur = t
        while cur is not None and cur != grain:
            needed.add(cur)
            cur = reached[cur]

    steps, fanout = list(forced), []
    for s in forced:                                       # fan-out on declared joins
        if s["to_many"]:
            fanout.append(f"{s['table']} (declared 1:many)")
    for t in order:                                        # FK joins, in BFS order
        if t not in needed or t in forced_tables:
            continue
        edge = via[t]
        to_many = (t == edge["many"])                      # stepped from grain-side into a many table
        steps.append({"table": t, "on": edge["on"], "to_many": to_many})
        if to_many:
            fanout.append(f"{t} (1:many via {edge['on']})")

    many_tables = [s_["table"] for s_ in steps if s_["to_many"]]

    if fanout and not _survives_fanout(plan, many_tables):
        # A grain aggregate over a 1:many join multiplies rows → wrong total. Never return
        # the number; `firm_count` by shortage status would report 1,624 firms where there
        # are 1,440, with Hospira counted 195 times. That is the dangerous kind of wrong —
        # right order of magnitude, no error, invisible in review.
        #
        # But refuse only if nothing else answers it. The catalogue usually holds a metric
        # that does, at the child grain with a DISTINCT key, and saying "no" while a correct
        # plan sits one name away is its own failure. Naming it makes the repair loop useful:
        # a rejected plan goes back with the fix attached, not just the diagnosis.
        alts = _distinct_alternative(grain, many_tables)
        hint = ("; use a composed measure instead — " + " or ".join(alts)) if alts else ""
        raise FanoutError(
            f"aggregating {grain} across a 1:many join would double-count: "
            f"{', '.join(fanout)}{hint}",
            grain=grain, joins=fanout, alternatives=alts)

    # NO CROSS JOINS. Every step carries an ON condition, because every step came from a
    # declared foreign key — an unreachable table raises above rather than being glued on. So
    # this cannot fire today; it exists because the failure it guards against is silent. A
    # join with no condition multiplies the two tables together and still returns a number,
    # and that number looks exactly like an answer.
    for st in steps:
        if not str(st.get("on", "")).strip():
            raise SemanticError(
                f"join to {st['table']!r} has no condition; a cross join would multiply rows "
                "rather than relate them", grain=grain, table=st["table"])

    return {"grain": grain, "steps": steps, "fanout": fanout, "many_tables": many_tables}


# ---- check 3: filter-type compatibility ---------------------------------------------------
def _looks_numeric(v) -> bool:
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return True
    return isinstance(v, str) and v.strip().lstrip("-").replace(".", "", 1).isdigit()


def check_filter_types(plan) -> None:
    for f in plan.filters:
        col = catalog.FILTERS[f.field]
        ctype = catalog.column_type(col)
        vals = f.value if isinstance(f.value, (list, tuple)) else [f.value]
        if ctype in ("int", "real"):
            bad = [v for v in vals if not _looks_numeric(v)]
            if bad:
                raise FilterTypeError(
                    f"filter {f.field!r} is numeric ({ctype}) but got {bad!r}", field=f.field)
        # date columns: accept ISO-ish strings; reject obvious non-dates
        if ctype == "date":
            for v in vals:
                s = str(v)
                if not (len(s) >= 8 and s[:4].isdigit()):
                    raise FilterTypeError(
                        f"filter {f.field!r} is a date but got {v!r}", field=f.field)


# ---- check 4: citation existence (shared by the Contract Analyst) -------------------------
def check_citations(cited_ids, retrieved_ids) -> list[str]:
    """Return any cited chunk ids that were NOT in the retrieved set (hallucinated citations).
    Empty list = every citation is grounded."""
    retrieved = set(retrieved_ids)
    return [c for c in cited_ids if c not in retrieved]
