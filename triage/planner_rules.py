"""Rule-based NL → QueryPlan — the KEYLESS stand-in for the LLM planner.

The whole architecture rests on the model only ever filling a typed `QueryPlan`; a deterministic
compiler does the rest. That means the planner is swappable: this keyword mapper produces the
exact same `QueryPlan` an LLM would, so the entire downstream pipeline (compile → semantic
checks → execute → answer) is demonstrable end-to-end with no API key. The LLM planner is a
drop-in that handles paraphrase and ambiguity better — it is not doing anything structurally
different.
"""
from __future__ import annotations
import re

from .plan import QueryPlan
from .entities import linker, normalize as N
from .errors import OutOfScope, EntityAmbiguous

# keyword → metric (first match wins; order matters for specificity)
_METRIC_RULES = [
    (r"\bon[- ]?time\b|\bon time\b", "on_time_rate"),
    (r"\bdays? late\b|\bhow late\b|\blateness\b|\bdelay\b", "avg_days_late"),
    (r"\blate (shipment|deliver)", "late_shipment_count"),
    (r"\bpartial\b|\bshort (ship|receipt)", "partial_rate"),
    (r"\bspend\b|\bcost\b|\bvalue\b", "total_spend"),
    (r"\bdays? of supply\b|\binventory\b|\bstock\b", "avg_days_of_supply"),
    (r"\bhow many (purchase )?orders?\b|\bnumber of (purchase )?orders?\b|\bpo count", "po_count"),
    (r"\bhow many\b|\bnumber of\b|\bcount\b", "shipment_count"),
]
_DIM_RULES = [
    (r"\bby supplier\b|\bper supplier\b|\beach supplier\b", "supplier"),
    (r"\bby country\b|\bper country\b", "country"),
    (r"\bby quarter\b|\bper quarter\b|\bover time\b|\btrend\b", "quarter"),
    (r"\bby tier\b|\bby reliability\b", "reliability_tier"),
    (r"\bby material type\b|\bby type\b", "material_type"),
    (r"\bby material\b(?! type)|\bper material\b", "material"),
    (r"\bby site\b|\bper site\b", "site"),
]
_QUARTER_RE = re.compile(r"\b(20\d{2}-Q[1-4])\b", re.I)


def plan_from_text(question: str, con) -> tuple[QueryPlan, dict]:
    q = question.lower()
    trace: dict = {"detected": {}}

    metrics = []
    for pat, metric in _METRIC_RULES:
        if re.search(pat, q) and metric not in metrics:
            metrics.append(metric)
    if not metrics:
        raise OutOfScope(
            "Outside what I can answer from supplier and contract data. Try: "
            "'on-time rate by supplier', 'total spend by material', 'late shipments in 2025-Q2'.")
    trace["detected"]["metrics"] = metrics

    dimensions = []
    for pat, dim in _DIM_RULES:
        if re.search(pat, q) and dim not in dimensions:
            dimensions.append(dim)
    trace["detected"]["dimensions"] = dimensions

    filters, entities = [], []

    # structured ids (regex, exact) → the right filter field
    for m in N._ANY_ID.finditer(question):
        r = linker.resolve(m.group(0), con)
        entities.append(r)
        if r["decision"] == "resolve":
            field = {"supplier": "supplier_id", "material": "material_id",
                     "po": "po_id", "site": "site"}.get(r["entity_type"])
            if field:
                filters.append({"field": field, "op": "=", "value": r["entity_id"]})

    # country words
    for word in re.findall(r"[A-Za-z]+", question):
        if word.lower() in N.COUNTRY_VOCAB and len(word) > 2:
            filters.append({"field": "country", "op": "=", "value": N.COUNTRY_VOCAB[word.lower()]})
            entities.append({"decision": "resolve", "entity_type": "country",
                             "entity_id": N.COUNTRY_VOCAB[word.lower()], "method": "vocab"})

    # supplier short-names mentioned by name → resolve (may open the clarification gate)
    known = [row["short_name"] for row in con.execute("SELECT short_name FROM suppliers")]
    for name in known:
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", q):
            r = linker.resolve(name, con)
            entities.append(r)
            if r["decision"] == "ask":
                raise EntityAmbiguous(
                    f"Two suppliers match {name!r}. Which did you mean?",
                    candidates=r["candidates"])
            if r["decision"] == "resolve":
                filters.append({"field": "supplier_id", "op": "=", "value": r["entity_id"]})

    # quarters, and simple qualifiers
    for m in _QUARTER_RE.finditer(question):
        filters.append({"field": "quarter", "op": "=", "value": m.group(1).upper()})
    if re.search(r"\bsole[- ]?sourced\b", q):
        filters.append({"field": "is_sole_sourced", "op": "=", "value": 1})
    tier = re.search(r"\btier ([abc])\b", q)
    if tier:
        filters.append({"field": "reliability_tier", "op": "=", "value": tier.group(1).upper()})

    trace["detected"]["filters"] = filters
    trace["detected"]["entities"] = entities

    # order: worst/lowest → ascending; best/highest/top/most → descending
    descending = not bool(re.search(r"\bworst\b|\blowest\b|\bleast\b|\bbottom\b", q))
    order_by = metrics[0] if dimensions else None

    plan = QueryPlan(metrics=metrics, dimensions=dimensions, filters=filters,
                     order_by=order_by, descending=descending,
                     limit=10 if dimensions else 100)
    return plan, trace
