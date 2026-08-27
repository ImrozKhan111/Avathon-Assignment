# Build Plan & Status

Scoped so the **reasoning**, not the code volume, is what gets reviewed. Target ~25 files. The
risk over 48h isn't building too little — it's building a second semantic layer and running out
of time before the evaluation, which is the part that converts engineering into score.

## The pick — S1 Supply Chain × Track A (Agentic)

The only scenario with a genuine structured/unstructured split baked into the business process:
shipment records in tables, SLA remedies in contract prose, and the interesting decisions
needing both. You can't know at build time which of three question shapes arrives or how many
sources it needs — that runtime routing is the whole justification for agents.

Domain: **pharma API / excipient sourcing** — sole-sourced APIs and quarter-long qualification
lead times make the stakes real, and suppliers are organisations (almost no person-name
entities), which sidesteps the hardest entity-resolution class for free.

## Architecture (six nodes, each with a reason to exist separately)

```
question → Guardrail+Transform → Orchestrator → { Data Analyst | Contract Analyst }
                                                      → Validator → Planner → Human gate → answer
```

- **Guardrail+Transform** — coreference on raw input + safety screen; confines all memory to one node.
- **Orchestrator** — scope check (refuse out-of-domain before spending a token) + DAG plan.
- **Data Analyst** — NL → typed `QueryPlan` → deterministic SQLite compiler. No free-form SQL.
- **Contract Analyst** — clause retrieval (FAISS + BM25); every claim traces to a retrieved span.
- **Validator** — disinterested critic (cheaper model); the only node that sees both outputs, so
  it can detect a contradiction rather than silently merge one.
- **Planner + Human gate** — separates "what is true" from "what to do"; approval is by stored
  proposal id (approve-then-re-derive is a real money-bug class).

## Status — what's built (the deterministic crown jewel, H00–H21)

| Piece | File | State |
|---|---|---|
| Synthetic generator (8 tables, log-normal delay + regime shift) | `data/generate.py`, `data/corpus_gen.py` | ✅ runs, seeded |
| Governed catalogue (metrics/dims/filters/FK graph) | `triage/catalog.py` | ✅ |
| Typed QueryPlan (catalogue closed over the type) | `triage/plan.py` | ✅ |
| Deterministic compiler (parameterised SQL) | `triage/compiler.py` | ✅ |
| Four semantic checks (join-path, **fan-out**, filter-type, citation) | `triage/semantic.py` | ✅ |
| Typed error taxonomy (retryability = class property) | `triage/errors.py` | ✅ |
| Ingest-time, type-dispatched entity resolution | `triage/entities/` | ✅ |
| Golden tests (compiler / semantic / entities) | `tests/` | ✅ 27 pass, <0.2s, offline |
| CLI (question → plan → compile → run → JSON trace) | `cli.py`, `triage/planner_rules.py` | ✅ keyless |

The rule planner is the **keyless stand-in** for the LLM planner — it fills the *same* typed
`QueryPlan`, so the whole pipeline is demonstrable end-to-end with no API key.

## Next (the LLM agent layer + evaluation — H21 onward)

- **Contract Analyst** — clause-level chunking, FAISS+BM25 fusion, entity-metadata filter, span-cited answers.
- **Orchestrator** — LLM DAG planner over the deterministic tools, supervisor re-plan loop, global budget.
- **Guardrail+Transform** — referring-expression detection, one conditional small-model call, binding expiry.
- **Validator + Planner** — cross-agent identity/conflict check, `ActionProposal` + resume-by-id approval gate.
- **Model strategy** — tiered (`triage/llm.py`, pluggable): strongest for DAG planning, none for scope/extraction.
- **Evaluation (write it BLIND, before the system works)** — 30 questions with ground truth
  (8 single-hop · 6 clause · 8 cross-source · 4 absence · 4 out-of-scope); run all 30 stateless;
  test multi-turn separately. Ablations: single-LLM baseline, no-Validator, all-strong-vs-tiered.

## Ten pre-argued decisions (for the 30% Algorithm-Selection dimension)

1. Agents over a single-LLM pipeline — source needed isn't known until the question arrives.
2. Compiled query plans over LLM-authored SQL — a hallucinated column is structurally impossible.
3. Six nodes, not three or ten — the Validator is the only node positioned to see both outputs.
4. Indexed table over a knowledge graph — at ~2k mention rows an index beats a graph DB outright.
5. Ingest-time, type-dispatched resolution — one fuzzy threshold across all types is the mistake.
6. Tiered models, cheapest tier being none — the plan-first compiler makes small models viable.
7. Turn context, not episodic memory — stale "Kraylon was at risk" must be re-derived from live data.
8. SQLite + FAISS over Postgres + a vector server — reproducibility from a clean clone.
9. Clause-level chunking — a remedy severed from its cure period is worse than useless.
10. Synthetic over open data — control of the disruption regime is what makes ground truth verifiable.
