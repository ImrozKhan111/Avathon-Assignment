"""Contract / incident / audit corpus — generated from templates you control.

~30 documents: 18 supplier agreements, 8 incident/CAPA reports, 5 quality-audit summaries.
Because provenance is controlled, every eval question maps to a known clause in a known doc —
which is what lets the retrieval evaluation have real ground truth.

Contracts are written with explicit numbered clauses (§) so the Contract Analyst can chunk on
the clause boundary — every retrieved chunk is then a complete, citable legal unit, not a
mid-obligation token window. Each document carries its supplier_id so ingest-time entity
resolution has an unambiguous anchor.

A manifest (corpus/manifest.json) records doc_id → {supplier_id, materials, doc_type} so the
eval harness and the entity linker seed can reference it deterministically.
"""
from __future__ import annotations
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")

# per-agreement clause parameters vary so questions have distinct, checkable answers
_CURE_DAYS = [10, 15, 20, 30]
_PENALTY = ["0.5% of the affected purchase order value per day of delay, capped at 10%",
            "1.0% of the affected purchase order value per week of delay, capped at 15%",
            "USD 250 per day of delay for the first 10 days, then USD 500 per day thereafter",
            "a service credit equal to 5% of the quarterly spend for the affected material"]
_ON_TIME = [90, 92, 95]


def _agreement(supplier, materials_covered) -> str:
    sid = supplier["supplier_id"]
    name = supplier["name"]
    ot = supplier.get("on_time_threshold_pct", 95)
    cure = supplier["_cure_days"]
    penalty = supplier["_penalty"]
    mats = ", ".join(f'{m["name"]} ({m["material_id"]})' for m in materials_covered)
    return f"""SUPPLY AGREEMENT — {name}
Supplier ID: {sid}
Materials in scope: {mats}

§1. Term and Scope. This Agreement governs the supply by {name} ("Supplier", {sid}) of the
materials listed above to the Buyer's manufacturing sites. It is effective on the date of last
signature and continues for an initial term of three (3) years.

§2. Delivery Performance. Supplier shall maintain an on-time delivery rate of at least {ot}%,
measured quarterly as the proportion of shipment lines received on or before the promised
delivery date. A shipment is "on time" if received no later than the promised date.

§3. Cure Period. If Supplier's on-time delivery rate falls below the threshold in §2 for any
calendar quarter, Buyer shall notify Supplier in writing, and Supplier shall have {cure} days
from receipt of notice to present and begin executing a corrective action plan (the "Cure
Period"). Failure to cure within the Cure Period constitutes a material breach.

§4. Late-Delivery Remedies. For any shipment received after the promised date, Buyer is
entitled to {penalty}. These remedies are in addition to, and not in lieu of, any other rights
under this Agreement. Buyer may also require Supplier to ship by expedited freight at Supplier's
expense where the delay exceeds five (5) days.

§5. Termination. Buyer may terminate this Agreement (a) for cause, immediately upon an uncured
material breach under §3; or (b) for convenience, upon ninety (90) days' written notice.
Termination for cause does not relieve Supplier of liability for remedies accrued under §4.

§6. Force Majeure. Neither party is liable for delay or failure to perform caused by events
beyond its reasonable control, including natural disaster, war, epidemic, or governmental
action, provided the affected party gives prompt notice and uses commercially reasonable
efforts to mitigate. Force majeure does not excuse payment obligations already due, and relief
under this §6 is unavailable where the delay arises from Supplier's failure to maintain
qualified alternate capacity for a sole-sourced material.

§7. Dual Sourcing and Continuity. For any material designated sole-sourced, Supplier shall
maintain a business-continuity plan and shall not object to Buyer qualifying an alternate
source. Buyer's qualification of an alternate source is not a breach of any exclusivity.
"""


def _incident(supplier, material) -> str:
    sid = supplier["supplier_id"]
    return f"""INCIDENT / CAPA REPORT
Supplier: {supplier['name']} ({sid})
Affected material: {material['name']} ({material['material_id']})

1. Summary. A cluster of late deliveries was observed against promised dates during the
reporting window, exceeding the delivery-performance threshold in the governing supply
agreement. This report documents the root-cause analysis and corrective/preventive actions.

2. Root Cause. Investigation attributes the delays to a regional logistics disruption affecting
outbound freight from the Supplier's primary site, compounded by the absence of a qualified
alternate lane for the affected material.

3. Corrective Action. Supplier has secured a secondary freight lane and committed to a revised
promised-date methodology that includes a buffer for customs clearance.

4. Preventive Action. Buyer's supply-continuity team has initiated qualification of an alternate
source for the affected material, consistent with §7 of the supply agreement. Estimated
qualification lead time is one to two quarters.

5. Disposition. The incident is classified as a temporary disruption rather than a systemic
capability gap; monitoring continues for two subsequent quarters before closure.
"""


def _audit(supplier) -> str:
    sid = supplier["supplier_id"]
    return f"""QUALITY AUDIT SUMMARY
Supplier: {supplier['name']} ({sid})

Scope. Routine periodic quality-systems audit covering change control, deviation management,
and supply-continuity readiness. This summary excludes GMP inspection findings, which are
tracked separately.

Findings. No critical observations. One major observation regarding the timeliness of
deviation closure. Delivery-performance records were reviewed and reconciled against the
Buyer's receiving data; minor discrepancies in partial-receipt recording were noted and
attributed to timing of goods-receipt postings.

Continuity Readiness. Supplier maintains a business-continuity plan. For sole-sourced
materials, alternate-capacity qualification is identified as an area for improvement.

Overall Rating. Acceptable, with the noted major observation to be addressed within the next
audit cycle.
"""


def build_corpus(rng, suppliers, materials, sup_materials) -> int:
    os.makedirs(CORPUS, exist_ok=True)
    # clear stale docs
    for f in os.listdir(CORPUS):
        if f.endswith((".txt", ".json")):
            os.remove(os.path.join(CORPUS, f))

    mats_by_supplier: dict[str, list] = {}
    mat_by_id = {m["material_id"]: m for m in materials}
    for sm in sup_materials:
        mats_by_supplier.setdefault(sm["supplier_id"], []).append(mat_by_id[sm["material_id"]])

    manifest = {}
    # 18 supplier agreements — pick the first 18 suppliers that actually supply something
    agreement_suppliers = [s for s in suppliers if s["supplier_id"] in mats_by_supplier][:18]
    for s in agreement_suppliers:
        s = dict(s)
        s["on_time_threshold_pct"] = rng.choice(_ON_TIME)
        s["_cure_days"] = rng.choice(_CURE_DAYS)
        s["_penalty"] = rng.choice(_PENALTY)
        covered = mats_by_supplier[s["supplier_id"]][:3]
        doc_id = f"AGR-{s['supplier_id']}"
        with open(os.path.join(CORPUS, f"{doc_id}.txt"), "w") as f:
            f.write(_agreement(s, covered))
        manifest[doc_id] = {"doc_type": "supply_agreement", "supplier_id": s["supplier_id"],
                            "materials": [m["material_id"] for m in covered],
                            "on_time_threshold_pct": s["on_time_threshold_pct"],
                            "cure_days": s["_cure_days"], "penalty": s["_penalty"]}

    # 8 incident/CAPA — prefer suppliers in the regime-shift country (they actually slipped)
    from data.generate import REGIME_COUNTRY
    regime_suppliers = [s for s in agreement_suppliers if s["country"] == REGIME_COUNTRY]
    incident_suppliers = (regime_suppliers + agreement_suppliers)[:8]
    for i, s in enumerate(incident_suppliers, 1):
        mat = mats_by_supplier[s["supplier_id"]][0]
        doc_id = f"INC-{i:02d}-{s['supplier_id']}"
        with open(os.path.join(CORPUS, f"{doc_id}.txt"), "w") as f:
            f.write(_incident(s, mat))
        manifest[doc_id] = {"doc_type": "incident_capa", "supplier_id": s["supplier_id"],
                            "materials": [mat["material_id"]]}

    # 5 quality audits
    for i, s in enumerate(agreement_suppliers[:5], 1):
        doc_id = f"AUD-{i:02d}-{s['supplier_id']}"
        with open(os.path.join(CORPUS, f"{doc_id}.txt"), "w") as f:
            f.write(_audit(s))
        manifest[doc_id] = {"doc_type": "quality_audit", "supplier_id": s["supplier_id"],
                            "materials": []}

    with open(os.path.join(CORPUS, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return len(manifest)
