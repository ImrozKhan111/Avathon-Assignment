# Supplier Triage

A multi-agent system that decides whether a late shipment is a **blip or a disruption** —
and what the contract entitles you to do about it. Built for the Avathon AI Intelligence
Challenge (S1 Supply Chain · Track A Agentic).

The interesting decisions live at the seam between two kinds of source:

| Question a planner asks | Sources needed |
|---|---|
| "Which suppliers missed their on-time threshold last quarter?" | structured only (SQLite) |
| "What's our remedy if Kraylon is 10 days late on API-114?" | contract prose only (retrieval) |
| "Should we dual-source Kraylon?" | both, reasoned across |

You cannot know at build time which arrives or how many sources it needs — that runtime
routing is the whole justification for an agent system.

## Design spine (what makes this reviewable, not just runnable)

- **Compiled query plans, not LLM-authored SQL.** The model fills a *typed* `QueryPlan`
  referencing only governed metric names; a deterministic compiler emits the SQL. A
  hallucinated column is structurally impossible (`Enum` closed over the catalogue +
  `extra="forbid"`), not caught after the fact. → `triage/plan.py`, `triage/compiler.py`
- **Four semantic checks the schema can't do**: join-path reachability, **fan-out
  detection** (the double-counting money bug), filter-type compatibility, citation
  existence. → `triage/semantic.py`
- **Ingest-time, type-dispatched entity resolution.** Regex for structured ids,
  normalisation for organisations — one fuzzy threshold across all types is the actual
  mistake. → `triage/entities/`
- **The deterministic core needs no LLM and no API key**, which is what makes it
  golden-testable and reproducible from a clean clone.

## Quick start (no API key needed for the deterministic path)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m data.generate            # build the SQLite DB + contract corpus (seeded)
pytest -q                          # ~golden tests, run in seconds, offline
python cli.py "on-time rate by supplier last quarter"   # structured question, end-to-end
```

## Layout

```
data/generate.py     synthetic generator (log-normal delay + injected regime shift)
triage/catalog.py    metric catalogue + schema columns (single source of truth)
triage/plan.py       typed QueryPlan (catalogue closed over the type)
triage/compiler.py   QueryPlan -> parameterised SQL (deterministic)
triage/semantic.py   join-path / fan-out / filter-type / citation checks
triage/entities/     type-dispatched ingest-time resolution + alias/mention tables
triage/errors.py     typed error taxonomy (retryability is a class property)
cli.py               ask a question, get rows + the plan + a JSON trace
eval/                30 questions with ground truth, written blind
```

## Status

The deterministic **crown jewel** (generator → catalogue → plan → compiler → semantic
checks → entity linker → tests → CLI) is built and runs offline. The LLM agent layer
(orchestrator DAG, contract analyst retrieval, validator, planner + approval gate) plugs
into these deterministic tools — see `docs/BUILD_PLAN.md` for the full 48-hour schedule.
