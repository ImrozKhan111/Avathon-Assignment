"""QueryPlan → parameterised SQL. Deterministic: given a plan, the SQL is a pure function of it.

The model never touches this. Every value is a bound parameter (no injection), every column
comes from the catalogue, and the plan has already passed the semantic checks before a string is
built. This is what makes golden tests possible — plan in, exact SQL out — and it's the reason a
7B model is viable downstream: the precision requirement lives here, not in the model.
"""
from __future__ import annotations

from . import catalog, semantic
from .errors import PolicyDenied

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

    # FROM + JOINs (BFS order → each join references an already-present table).
    #
    # LEFT, not INNER, and this is not a preference. The fan-out check has already refused
    # every 1:many step, so each surviving join is many→one FROM the grain: a LEFT JOIN
    # therefore preserves exactly the grain rows, one apiece, and COUNT(*) stays correct.
    # The two forms then differ in one case only — a NULL or orphaned FK — where INNER drops
    # the row and LEFT keeps it. INNER was silently wrong there: `document_count` by firm
    # returned 6 of 20 documents, because 14 warning letters have no registrant, and the
    # only visible symptom was a smaller number. Filters are unaffected: `WHERE firms.name
    # = ?` rejects NULL regardless, so asking for a firm still excludes the unattributed.
    from_sql = f"FROM {grain}"
    for s in jp["steps"]:
        from_sql += f"\n  LEFT JOIN {s['table']} ON {s['on']}"

    # WHERE (parameterised)
    where_parts, params = [], []
    for f in plan.filters:
        col = catalog.FILTERS[f.field]
        if f.op in ("in", "not_in"):
            vals = f.value if isinstance(f.value, (list, tuple)) else [f.value]
            ph = ", ".join("?" for _ in vals)
            where_parts.append(f"{col} {'IN' if f.op == 'in' else 'NOT IN'} ({ph})")
            params.extend(vals)
        else:
            where_parts.append(f"{col} {_OP_SQL[f.op]} ?")
            params.append(f.value)
    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    group_sql = ("GROUP BY " + ", ".join(group_cols)) if group_cols else ""

    # ORDER BY: explicit, else first metric desc when grouping
    order_sql = ""
    order_key = plan.order_by or (plan.metric_strs()[0] if group_cols else None)
    if order_key:
        order_sql = f"ORDER BY {order_key} {'DESC' if plan.descending else 'ASC'}"

    sql = "\n".join(p for p in [
        "SELECT " + ", ".join(select_parts), from_sql, where_sql, group_sql, order_sql,
        f"LIMIT {plan.limit}"] if p)

    meta = {"grain": grain, "joins": [s["table"] for s in jp["steps"]],
            "dimensions": list(plan.dimensions), "metrics": plan.metric_strs()}
    return sql, params, meta
