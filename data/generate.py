"""Synthetic supply-chain generator — deterministic, seeded, reproducible from a clean clone.

Eight tables (suppliers, materials, supplier_materials, sites, purchase_orders, shipments,
inventory, demand_forecast) plus a contract/incident corpus of ~30 documents.

The generator's one real idea: shipment lead-time delay is **log-normal with a per-supplier
tier parameter**, plus an **injected regime shift** — a window in which every supplier in one
country slips hard. That single mechanism is what makes "blip or disruption?" a genuine
inference rather than a threshold check, and it gives every eval question a verifiable answer.

Design choices worth naming in the write-up:
  * Suppliers are ORGANISATIONS, materials/POs are structured IDs — almost no person-name
    entities, which sidesteps the hardest class of entity resolution for free.
  * Everything is seeded; distribution assumptions are stated in docstrings, not hidden.
"""
from __future__ import annotations
import os
import math
import random
import sqlite3
import datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "supplier_triage.db")
CORPUS = os.path.join(HERE, "corpus")

SEED = 20260827
N_SUPPLIERS = 40
N_MATERIALS = 60
N_SITES = 5
N_POS = 5000
QUARTERS = ["2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4",
            "2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4"]

# The regime shift: every supplier in this country slips hard during this quarter window.
# This is the "disruption" the system must distinguish from routine "blip" variance.
REGIME_COUNTRY = "IN"
REGIME_QUARTERS = {"2025-Q2", "2025-Q3"}

COUNTRIES = ["US", "DE", "IN", "CH", "IE", "CN", "JP"]
# supplier reliability tiers → the mu of the log-normal delay (days). Higher = slower/riskier.
TIER_MU = {"A": 0.4, "B": 1.0, "C": 1.7}          # exp(mu) ≈ 1.5 / 2.7 / 5.5 days typical
TIER_SIGMA = 0.6

_ORG_STEMS = ["Kraylon", "Nordis", "Veremab", "Sanuvo", "Trilex", "Bexar", "Orlanic", "Cindra",
              "Pharos", "Meridale", "Aptivon", "Zelmark", "Corvane", "Delphia", "Ostrom",
              "Hylant", "Veranova", "Sciogen", "Adalane", "Brunix", "Calyx", "Denovex",
              "Ferren", "Galenix", "Hexal-Bright", "Imvara", "Juno-Chem", "Kelmore", "Lumira",
              "Maritek", "Novash", "Optera", "Praxor", "Quanterix-B", "Rselo", "Synthara",
              "Tavion", "Umbriel", "Vantek", "Welbech"]
_ORG_SUFFIX = ["Pharmaceuticals Ltd.", "Pharma GmbH", "API Sciences", "Fine Chemicals",
               "Biologics Inc.", "Chemie AG", "Labs Pvt Ltd", "Ingredients Co."]

# material name fragments — APIs and excipients (structured, no person names)
_API_STEMS = ["apixaban", "osimertinib", "pembroluzin", "cardilol", "venetibax", "roflumide",
              "tenofir", "dapamet", "lorvastat", "empaglin", "sacubatril", "risperdon"]
_EXCIPIENTS = ["microcrystalline cellulose", "lactose monohydrate", "magnesium stearate",
               "povidone K30", "croscarmellose sodium", "hypromellose", "silicon dioxide",
               "titanium dioxide", "polyethylene glycol 4000", "sodium starch glycolate"]


def _q_to_dates(q: str) -> tuple[dt.date, dt.date]:
    year, qq = q.split("-Q")
    year, qq = int(year), int(qq)
    start_month = (qq - 1) * 3 + 1
    start = dt.date(year, start_month, 1)
    end_month = start_month + 2
    if end_month == 12:
        end = dt.date(year, 12, 31)
    else:
        end = dt.date(year, end_month + 1, 1) - dt.timedelta(days=1)
    return start, end


def _quarter_of(d: dt.date) -> str:
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def gen_suppliers(rng: random.Random) -> list[dict]:
    stems = _ORG_STEMS[:N_SUPPLIERS]
    out = []
    for i, stem in enumerate(stems, 1):
        tier = rng.choices(["A", "B", "C"], weights=[0.4, 0.4, 0.2])[0]
        out.append({
            "supplier_id": f"SUP-{i:04d}",
            "name": f"{stem} {rng.choice(_ORG_SUFFIX)}",
            "short_name": stem,
            "country": rng.choice(COUNTRIES),
            "reliability_tier": tier,
            # contractual on-time threshold (fraction of shipments on time)
            "on_time_threshold": rng.choice([0.90, 0.92, 0.95]),
        })
    return out


def gen_materials(rng: random.Random) -> list[dict]:
    out = []
    for i in range(1, N_MATERIALS + 1):
        is_api = i <= 30
        if is_api:
            name = f"{rng.choice(_API_STEMS)} API"
            mtype = "API"
        else:
            name = rng.choice(_EXCIPIENTS)
            mtype = "excipient"
        out.append({
            "material_id": f"MAT-{i:03d}",
            "name": name,
            "material_type": mtype,
            # sole-sourced APIs are the regulatory nightmare — mark ~1 in 4 APIs sole-sourced
            "is_sole_sourced": 1 if (is_api and rng.random() < 0.25) else 0,
        })
    return out


def gen_sites(rng: random.Random) -> list[dict]:
    names = ["Ringaskiddy", "Basel-West", "Research Triangle", "Singapore-Tuas", "Verona"]
    ctys = ["IE", "CH", "US", "SG", "IT"]
    return [{"site_id": f"SITE-{i+1:02d}", "name": names[i], "country": ctys[i]}
            for i in range(N_SITES)]


def gen_supplier_materials(rng, suppliers, materials) -> list[dict]:
    """Each supplier makes a handful of materials; each material has 1–3 suppliers (some sole)."""
    out, seen = [], set()
    by_material = {m["material_id"]: [] for m in materials}
    for m in materials:
        # sole-sourced → exactly 1 supplier; else 1–3
        n = 1 if m["is_sole_sourced"] else rng.choice([1, 2, 2, 3])
        picks = rng.sample(suppliers, n)
        for s in picks:
            key = (s["supplier_id"], m["material_id"])
            if key in seen:
                continue
            seen.add(key)
            by_material[m["material_id"]].append(s["supplier_id"])
            out.append({
                "supplier_id": s["supplier_id"], "material_id": m["material_id"],
                "unit_price": round(rng.uniform(50, 5000), 2),
                # qualification lead time — quarters to bring an alternate online (why shortages persist)
                "qualification_lead_time_days": rng.choice([90, 120, 180, 270, 365]),
            })
    return out


def _delay_days(rng, supplier, quarter) -> float:
    """Log-normal lead-time delay (days late vs promised). Per-supplier tier sets the mean;
    the injected regime shift adds a hard positive offset for one country in a window."""
    mu = TIER_MU[supplier["reliability_tier"]]
    # offset so a tier-A supplier is ~88% on time (90th pctile ≈ 0 late); tier C degrades
    # naturally; the regime shift below is what pushes an affected supplier toward 0%.
    base = rng.lognormvariate(mu, TIER_SIGMA) - 3.0
    if supplier["country"] == REGIME_COUNTRY and quarter in REGIME_QUARTERS:
        base += rng.lognormvariate(2.4, 0.4)          # the disruption: +~11 days typical
    return base


def gen_pos_and_shipments(rng, suppliers, sup_materials):
    pos, shipments = [], []
    sm_by_supplier = {}
    for sm in sup_materials:
        sm_by_supplier.setdefault(sm["supplier_id"], []).append(sm)
    suppliers_with_mats = [s for s in suppliers if s["supplier_id"] in sm_by_supplier]
    site_ids = [f"SITE-{i+1:02d}" for i in range(N_SITES)]
    po_counter = {}
    for n in range(N_POS):
        s = rng.choice(suppliers_with_mats)
        sm = rng.choice(sm_by_supplier[s["supplier_id"]])
        q = rng.choice(QUARTERS)
        qstart, qend = _q_to_dates(q)
        order_date = qstart + dt.timedelta(days=rng.randint(0, (qend - qstart).days))
        promised_lead = rng.choice([14, 21, 30, 45])
        promised_date = order_date + dt.timedelta(days=promised_lead)
        year = order_date.year
        po_counter[year] = po_counter.get(year, 0) + 1
        po_id = f"PO-{year}-{po_counter[year]:04d}"
        qty = rng.choice([500, 1000, 2000, 5000, 10000])
        pos.append({
            "po_id": po_id, "supplier_id": s["supplier_id"], "material_id": sm["material_id"],
            "site_id": rng.choice(site_ids), "order_date": order_date.isoformat(),
            "promised_date": promised_date.isoformat(), "quantity": qty, "quarter": q,
        })
        # shipment
        delay = _delay_days(rng, s, q)
        days_late = max(round(delay), -promised_lead + 1)   # can be early, but not before order
        received = promised_date + dt.timedelta(days=int(days_late))
        partial = 1 if rng.random() < 0.06 else 0
        qty_received = int(qty * (rng.uniform(0.6, 0.95) if partial else 1.0))
        shipments.append({
            "shipment_id": f"SHP-{n+1:05d}", "po_id": po_id,
            "promised_date": promised_date.isoformat(),
            "received_date": received.isoformat(),
            "days_late": int(days_late), "on_time": 1 if days_late <= 0 else 0,
            "quantity_received": qty_received, "is_partial": partial,
            "quarter_received": _quarter_of(received),
        })
    return pos, shipments


def gen_inventory(rng, materials, sites) -> list[dict]:
    out = []
    for m in materials:
        for s in sites:
            if rng.random() < 0.5:                    # not every material at every site
                continue
            safety = rng.choice([1000, 2000, 5000])
            on_hand = int(safety * rng.uniform(0.3, 3.0))
            daily_demand = max(1, rng.randint(20, 400))
            out.append({
                "material_id": m["material_id"], "site_id": s["site_id"],
                "on_hand_qty": on_hand, "safety_stock": safety,
                "days_of_supply": round(on_hand / daily_demand, 1),
            })
    return out


def gen_forecast(rng, materials) -> list[dict]:
    out = []
    for m in materials:
        base = rng.randint(5000, 50000)
        for q in QUARTERS:
            out.append({"material_id": m["material_id"], "quarter": q,
                        "forecast_qty": int(base * rng.uniform(0.8, 1.3))})
    return out


# ---------------------------------------------------------------- SQLite
SCHEMA = """
DROP TABLE IF EXISTS suppliers; DROP TABLE IF EXISTS materials;
DROP TABLE IF EXISTS supplier_materials; DROP TABLE IF EXISTS sites;
DROP TABLE IF EXISTS purchase_orders; DROP TABLE IF EXISTS shipments;
DROP TABLE IF EXISTS inventory; DROP TABLE IF EXISTS demand_forecast;

CREATE TABLE suppliers (
  supplier_id TEXT PRIMARY KEY, name TEXT, short_name TEXT, country TEXT,
  reliability_tier TEXT, on_time_threshold REAL);
CREATE TABLE materials (
  material_id TEXT PRIMARY KEY, name TEXT, material_type TEXT, is_sole_sourced INTEGER);
CREATE TABLE supplier_materials (
  supplier_id TEXT, material_id TEXT, unit_price REAL, qualification_lead_time_days INTEGER,
  FOREIGN KEY(supplier_id) REFERENCES suppliers(supplier_id),
  FOREIGN KEY(material_id) REFERENCES materials(material_id));
CREATE TABLE sites (site_id TEXT PRIMARY KEY, name TEXT, country TEXT);
CREATE TABLE purchase_orders (
  po_id TEXT PRIMARY KEY, supplier_id TEXT, material_id TEXT, site_id TEXT,
  order_date TEXT, promised_date TEXT, quantity INTEGER, quarter TEXT,
  FOREIGN KEY(supplier_id) REFERENCES suppliers(supplier_id),
  FOREIGN KEY(material_id) REFERENCES materials(material_id),
  FOREIGN KEY(site_id) REFERENCES sites(site_id));
CREATE TABLE shipments (
  shipment_id TEXT PRIMARY KEY, po_id TEXT, promised_date TEXT, received_date TEXT,
  days_late INTEGER, on_time INTEGER, quantity_received INTEGER, is_partial INTEGER,
  quarter_received TEXT,
  FOREIGN KEY(po_id) REFERENCES purchase_orders(po_id));
CREATE TABLE inventory (
  material_id TEXT, site_id TEXT, on_hand_qty INTEGER, safety_stock INTEGER, days_of_supply REAL,
  FOREIGN KEY(material_id) REFERENCES materials(material_id),
  FOREIGN KEY(site_id) REFERENCES sites(site_id));
CREATE TABLE demand_forecast (
  material_id TEXT, quarter TEXT, forecast_qty INTEGER,
  FOREIGN KEY(material_id) REFERENCES materials(material_id));

CREATE INDEX idx_po_supplier ON purchase_orders(supplier_id);
CREATE INDEX idx_po_material ON purchase_orders(material_id);
CREATE INDEX idx_shp_po ON shipments(po_id);
"""


def _insert(cur, table, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    cur.executemany(
        f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
        [[r[c] for c in cols] for r in rows])


def build_db(data) -> None:
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    cur = con.cursor()
    _insert(cur, "suppliers", data["suppliers"])
    _insert(cur, "materials", data["materials"])
    _insert(cur, "supplier_materials", data["supplier_materials"])
    _insert(cur, "sites", data["sites"])
    _insert(cur, "purchase_orders", data["purchase_orders"])
    _insert(cur, "shipments", data["shipments"])
    _insert(cur, "inventory", data["inventory"])
    _insert(cur, "demand_forecast", data["demand_forecast"])
    con.commit()
    con.close()


def main():
    rng = random.Random(SEED)
    suppliers = gen_suppliers(rng)
    materials = gen_materials(rng)
    sites = gen_sites(rng)
    sup_materials = gen_supplier_materials(rng, suppliers, materials)
    pos, shipments = gen_pos_and_shipments(rng, suppliers, sup_materials)
    inventory = gen_inventory(rng, materials, sites)
    forecast = gen_forecast(rng, materials)
    data = {"suppliers": suppliers, "materials": materials,
            "supplier_materials": sup_materials, "sites": sites,
            "purchase_orders": pos, "shipments": shipments,
            "inventory": inventory, "demand_forecast": forecast}
    build_db(data)

    # documents (contracts + incidents + audits) — imported lazily to keep this file cohesive
    from data.corpus_gen import build_corpus
    n_docs = build_corpus(rng, suppliers, materials, sup_materials)

    print(f"DB → {os.path.relpath(DB_PATH)}")
    print(f"  suppliers={len(suppliers)} materials={len(materials)} "
          f"supplier_materials={len(sup_materials)} POs={len(pos)} shipments={len(shipments)}")
    print(f"  inventory={len(inventory)} forecast={len(forecast)}")
    print(f"corpus → {os.path.relpath(CORPUS)}  ({n_docs} documents)")

    # entity linker runs as the LAST ingest stage — so entity_alias / entity_mention exist
    # before any agent, and the eval set can reference real entity ids.
    from triage.entities import linker
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    est = linker.build_index(con, corpus_dir=CORPUS)
    con.close()
    print(f"entity index → aliases={est['aliases']} mentions={est['mentions']}")
    print(f"regime shift: country={REGIME_COUNTRY} quarters={sorted(REGIME_QUARTERS)} "
          "(the 'disruption' the triage must distinguish from routine variance)")


if __name__ == "__main__":
    main()
