"""The governed catalogue — single source of truth for what can be asked of the structured side.

This is the deterministic layer the whole "no LLM writes SQL" argument rests on. The model may
only fill a typed plan that references **names defined here**; the compiler turns those names
into SQL. Three things live here:

  * TABLES / COLUMNS  — the schema, with column types (for filter-type checking).
  * FKS               — foreign-key edges with cardinality (child = many side). Drives both
                        join-path reachability AND fan-out detection.
  * METRICS / DIMENSIONS — the governed measures and grouping columns. A metric declares the
                        table it aggregates over (its GRAIN), which is what makes fan-out
                        detectable: aggregating a grain over a 1:many join double-counts.
"""
from __future__ import annotations

# ---- schema: table -> {column: type} ------------------------------------------------------
TABLES: dict[str, dict[str, str]] = {
    "suppliers": {"supplier_id": "text", "name": "text", "short_name": "text",
                  "country": "text", "reliability_tier": "text", "on_time_threshold": "real"},
    "materials": {"material_id": "text", "name": "text", "material_type": "text",
                  "is_sole_sourced": "int"},
    "supplier_materials": {"supplier_id": "text", "material_id": "text", "unit_price": "real",
                           "qualification_lead_time_days": "int"},
    "sites": {"site_id": "text", "name": "text", "country": "text"},
    "purchase_orders": {"po_id": "text", "supplier_id": "text", "material_id": "text",
                        "site_id": "text", "order_date": "date", "promised_date": "date",
                        "quantity": "int", "quarter": "text"},
    "shipments": {"shipment_id": "text", "po_id": "text", "promised_date": "date",
                  "received_date": "date", "days_late": "int", "on_time": "int",
                  "quantity_received": "int", "is_partial": "int", "quarter_received": "text"},
    "inventory": {"material_id": "text", "site_id": "text", "on_hand_qty": "int",
                  "safety_stock": "int", "days_of_supply": "real"},
    "demand_forecast": {"material_id": "text", "quarter": "text", "forecast_qty": "int"},
}

# ---- foreign keys: child (MANY side) references parent (ONE side) --------------------------
# cardinality is the whole point: stepping from a parent(one) into a child(many) multiplies
# rows → that is fan-out. Compound FKs (supplier_materials) are declared as extra_joins below.
FKS = [
    {"child": "purchase_orders", "parent": "suppliers", "on": ("supplier_id", "supplier_id")},
    {"child": "purchase_orders", "parent": "materials", "on": ("material_id", "material_id")},
    {"child": "purchase_orders", "parent": "sites",     "on": ("site_id", "site_id")},
    {"child": "shipments",       "parent": "purchase_orders", "on": ("po_id", "po_id")},
    {"child": "supplier_materials", "parent": "suppliers", "on": ("supplier_id", "supplier_id")},
    {"child": "supplier_materials", "parent": "materials", "on": ("material_id", "material_id")},
    {"child": "inventory",       "parent": "materials", "on": ("material_id", "material_id")},
    {"child": "inventory",       "parent": "sites",     "on": ("site_id", "site_id")},
    {"child": "demand_forecast", "parent": "materials", "on": ("material_id", "material_id")},
]

# ---- metrics: governed measures. `grain` = the table whose rows the aggregate ranges over. --
# `extra_joins` = joins beyond the FK graph (e.g. compound key), with to_many cardinality so
# the fan-out checker knows whether they multiply the grain.
METRICS: dict[str, dict] = {
    "shipment_count":   {"grain": "shipments", "sql": "COUNT(*)",
                         "desc": "number of shipment lines"},
    "on_time_rate":     {"grain": "shipments", "sql": "AVG(shipments.on_time)",
                         "desc": "fraction of shipments received on or before the promised date"},
    "late_shipment_count": {"grain": "shipments",
                         "sql": "SUM(CASE WHEN shipments.on_time = 0 THEN 1 ELSE 0 END)",
                         "desc": "count of shipments received after the promised date"},
    "avg_days_late":    {"grain": "shipments", "sql": "AVG(shipments.days_late)",
                         "desc": "average days late across all shipments (negative = early)"},
    "avg_delay_when_late": {"grain": "shipments",
                         "sql": "AVG(CASE WHEN shipments.on_time = 0 THEN shipments.days_late END)",
                         "desc": "average lateness of the shipments that were actually late"},
    "partial_rate":     {"grain": "shipments", "sql": "AVG(shipments.is_partial)",
                         "desc": "fraction of shipments received short (partial receipt)"},
    "po_count":         {"grain": "purchase_orders", "sql": "COUNT(*)",
                         "desc": "number of purchase orders"},
    "total_spend":      {"grain": "purchase_orders",
                         "sql": "SUM(purchase_orders.quantity * supplier_materials.unit_price)",
                         "desc": "total committed spend (order quantity × unit price)",
                         "extra_joins": [{"table": "supplier_materials", "to_many": False,
                                          "on": ["purchase_orders.supplier_id = supplier_materials.supplier_id",
                                                 "purchase_orders.material_id = supplier_materials.material_id"]}]},
    "avg_days_of_supply": {"grain": "inventory", "sql": "AVG(inventory.days_of_supply)",
                         "desc": "average days of on-hand supply cover"},
}

# ---- dimensions: safe grouping columns (name -> table.column) ------------------------------
DIMENSIONS: dict[str, str] = {
    "supplier": "suppliers.short_name",
    "supplier_id": "suppliers.supplier_id",
    "country": "suppliers.country",
    "reliability_tier": "suppliers.reliability_tier",
    "material": "materials.name",
    "material_id": "materials.material_id",
    "material_type": "materials.material_type",
    "site": "sites.name",
    "quarter": "purchase_orders.quarter",
}

# ---- filterable columns (name -> table.column) with their type ----------------------------
# resolved to a real column; the compiler parameterises every value (no injection).
FILTERS: dict[str, str] = {
    "supplier": "suppliers.short_name",
    "supplier_id": "suppliers.supplier_id",
    "supplier_name": "suppliers.name",
    "country": "suppliers.country",
    "reliability_tier": "suppliers.reliability_tier",
    "material": "materials.name",
    "material_id": "materials.material_id",
    "material_type": "materials.material_type",
    "is_sole_sourced": "materials.is_sole_sourced",
    "site": "sites.name",
    "quarter": "purchase_orders.quarter",
    "on_time": "shipments.on_time",
    "days_late": "shipments.days_late",
    "po_id": "purchase_orders.po_id",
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
    if "." not in table_col:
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
