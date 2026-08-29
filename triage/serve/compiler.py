"""QueryPlan → parameterised SQL. Deterministic: given a plan, the SQL is a pure function of it.

The model never touches this. Every value is a bound parameter (no injection), every column
comes from the catalogue, and the plan has already passed the semantic checks before a string is
built. This is what makes golden tests possible — plan in, exact SQL out — and it's the reason a
7B model is viable downstream: the precision requirement lives here, not in the model.
"""
from __future__ import annotations

from ..core import catalog
from . import semantic
from ..core.errors import PolicyDenied

_OP_SQL = {"=": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<=", "like": "LIKE"}


def compile(plan, rbac_denied_tables: set[str] | None = None) -> tuple[str, list, dict]:
    """Return (sql, params, meta). Runs the semantic checks first (they may raise). `meta`
    carries the join plan + column aliases for the trace and downstream validation."""
    jp = semantic.build_join_plan(plan)          # checks 1 (join path) + 2 (fan-out)
    semantic.check_filter_types(plan)            # check 3 (filter types)

    grain = jp["grain"]

    # RBAC — refuse before spending anything if the persona can't touch a required table
    if rbac_denied_tables:
        used = {grain} | {s["table"] for s in jp["steps"]}
        denied = used & rbac_denied_tables
        if denied:
            raise PolicyDenied(f"access policy denies tables: {sorted(denied)}", tables=sorted(denied))

    # SELECT: dimensions first (as their catalogue name), then metric expressions
    select_parts, group_cols = [], []
    for d in plan.dimensions:
        col = catalog.DIMENSIONS[d]
        select_parts.append(f"{col} AS {d}")
        group_cols.append(col)
    for m in plan.metric_strs():
        select_parts.append(f"{catalog.METRICS[m]['sql']} AS {m}")
    # Composed measures render exactly like declared ones. The alias is derived from the
    # aggregate and column rather than chosen, so the same measure always produces the same
    # SQL — which is what keeps golden tests meaningful now that measures are not pre-named.
    for sql_expr, alias in plan.measure_sql():
        select_parts.append(f"{sql_expr} AS {alias}")

    # Every filter becomes a fragment plus its bound values; WHERE it lands is decided below.
    def _fragment(f) -> tuple[str, list]:
        col = catalog.FILTERS[f.field]
        if f.op in ("in", "not_in"):
            vals = list(f.value) if isinstance(f.value, (list, tuple)) else [f.value]
            ph = ", ".join("?" for _ in vals)
            return f"{col} {'IN' if f.op == 'in' else 'NOT IN'} ({ph})", vals
        return f"{col} {_OP_SQL[f.op]} ?", [f.value]

    # A filter on a JOINED table means two different questions, and only the plan can say
    # which. In WHERE it drops every row with no match — "firms that HAVE a Class I recall".
    # In the join's ON clause it keeps them — "every firm, and how many Class I recalls it
    # has, including the zeros". The SQL differs by one keyword and the answers differ by
    # 1,375 rows, so `include_unmatched` is asked for rather than inferred.
    joined_tables = {s["table"] for s in jp["steps"]}
    on_extra: dict[str, list[tuple[str, list]]] = {}
    where_parts, where_params = [], []
    for f in plan.filters:
        frag, vals = _fragment(f)
        table = catalog.FILTERS[f.field].split(".")[0]
        if plan.include_unmatched and table in joined_tables:
            on_extra.setdefault(table, []).append((frag, vals))
        else:
            where_parts.append(frag)
            where_params.extend(vals)

    # FROM + JOINs (BFS order → each join references an already-present table).
    #
    # LEFT, not INNER, and this is not a preference. Every many→one step preserves exactly
    # the grain rows, one apiece, so COUNT(*) stays correct; the two forms then differ in
    # one case only — a NULL or orphaned FK — where INNER drops the row and LEFT keeps it.
    # INNER was silently wrong there: `document_count` by firm returned 6 of 20 documents,
    # because 14 warning letters have no registrant, and a smaller number was the only
    # symptom. A 1:many step reaches here only when `_survives_fanout` proved the metrics
    # are anchored to the fanned table, where LEFT is what makes the zeros appear at all.
    #
    # Parameters are collected in EMISSION order, not plan order: ON clauses are bound
    # before WHERE, and SQLite binds positionally.
    from_sql, params = f"FROM {grain}", []
    for st in jp["steps"]:
        conds = [st["on"]]
        for frag, vals in on_extra.get(st["table"], []):
            conds.append(frag)
            params.extend(vals)
        from_sql += f"\n  LEFT JOIN {st['table']} ON " + " AND ".join(conds)
    params.extend(where_params)

    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    group_sql = ("GROUP BY " + ", ".join(group_cols)) if group_cols else ""

    # ORDER BY: explicit, else first metric desc when grouping
    order_sql = ""
    measured = plan.metric_strs() + [a for _sql, a in plan.measure_sql()]
    order_key = plan.order_by or (measured[0] if group_cols else None)
    if order_key:
        order_sql = f"ORDER BY {order_key} {'DESC' if plan.descending else 'ASC'}"

    sql = "\n".join(p for p in [
        "SELECT " + ", ".join(select_parts), from_sql, where_sql, group_sql, order_sql,
        f"LIMIT {plan.limit}"] if p)

    meta = {"grain": grain, "joins": [st["table"] for st in jp["steps"]],
            "fanned_out": jp.get("many_tables", []),
            "include_unmatched": bool(plan.include_unmatched),
            "dimensions": list(plan.dimensions), "metrics": plan.metric_strs(),
            "measures": [a for _sql, a in plan.measure_sql()]}
    return sql, params, meta
