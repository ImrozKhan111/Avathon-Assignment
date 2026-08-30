# Supply Q&A

**Avathon AI Intelligence Challenge — Track A (Agentic / Multi-Agent AI) · Scenario S1
(Supply Chain Risk & Optimization).** Imroz Khan.

| | |
|---|---|
| **Track** | A — Agentic / Multi-Agent AI |
| **Scenario** | S1 — Supply Chain Risk & Optimization |
| **Problem** | Supplier due diligence. *Which of my suppliers are failing, and how badly?* — then, about the one that worries you, *have they disclosed anything about it themselves?* |
| **Data** | Real, candidate-sourced, open: [openFDA](https://open.fda.gov/) (drug shortages, enforcement/recalls, NDC product listings) and [SEC EDGAR](https://www.sec.gov/edgar) 10-K Item 1A risk factors). Committed as a dated snapshot; no synthetic data. |
| **Agents** | 5 — gate, planner, SQL planner, document retriever, synthesizer (+ an offline entity extractor) |
| **Orchestration** | LangGraph — `Send` fan-out for the typed DAG, `interrupt()` + a SQLite checkpointer for clarifications. The offline build never imports it. |
| **Architecture** | [`write-up/architecture.svg`](write-up/architecture.svg) — build time, the artefacts it produces, and which agent reads which |
| **Write-up** | [`write-up/WRITE_UP.md`](write-up/WRITE_UP.md) — the 1–2 page technical write-up |
| **Traces** | [`results/`](results/) — full agent interaction traces: a dependent two-node question, the human-in-the-loop clarification, and two failure paths |
| **Message schema** | [`docs/MESSAGE_SCHEMA.md`](docs/MESSAGE_SCHEMA.md) — every inter-agent message, typed, with example payloads |
| **Module map** | [`docs/MODULE_MAP.md`](docs/MODULE_MAP.md) — generated from the import graph: what runs per question vs. offline |
| **Video** | [5-minute walkthrough](https://drive.google.com/file/d/1x8T44fk_CF8x7jQhbNwWFD0l49xlAMCz/view?usp=sharing) — problem, the decisions and what was ruled out, results and limits, with the system running |
| **Data audit** | `python -m data.audit` — what the data does and does not support, as queries rather than claims |

A question-answering system over **real** pharmaceutical supply-chain data — FDA drug
shortages and recalls on the structured side, SEC risk disclosures on
the unstructured side — where the interesting questions need both.

Everything here is real. There is no synthetic generator: the structured tables come from
openFDA, the documents from SEC EDGAR, and both are committed as a dated snapshot so the
build is reproducible from a clean clone without touching the network.

## Why both halves are needed

| Question | Sources |
|---|---|
| "Which firms have the most drug shortages?" | structured only (SQLite) |
| "What does Pfizer say about its own supply risk?" | disclosure prose only (retrieval) |
| "How many recalls does Pfizer have, and what does its 10-K say about manufacturing risk?" | both, in one answer |

You cannot know at build time which a question needs. That runtime routing is the whole
justification for the architecture: the planner in `triage/serve/planner.py` turns one
question into a typed DAG of `sql` and `docs` nodes, and an edge between them carries data —
the firms the SQL node resolves scope what the docs node retrieves.

![architecture](write-up/architecture.svg)

## The data

**Structured** — openFDA, public domain, no API key.

| Table | Rows | Source |
|---|---|---|
| `shortages` | 1,624 | `drug/shortages.json` |
| `recalls` | 17,897 | `drug/enforcement.json` |
| `firms` | 1,466 | resolved from the above |
| `products` | — | `drug/ndc.json`, per firm |

**Unstructured** — 6 documents, 207 retrievable chunks.

| Corpus | Docs | Typical size | Source |
|---|---|---|---|
| `corpus/filings/` | 6 | 1.2k–26k words | 10-K Item 1A supply-risk extracts |
| `corpus/warning_letters/` | 0 | 1.5k–2.5k words | FDA CGMP letters — **see caveat below** |

The filings corpus is deliberately restricted to firms that also appear in `shortages`
(Pfizer, Teva, Viatris, Amneal, Endo, ICU Medical). Without that overlap, "cross-source"
questions would be two unrelated lookups rather than one joined answer.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m data.build         # the whole offline build. ~10s, no API key, no network.
pytest -q                    # 314 tests, offline, ~3s, no API key

# One file for both secrets. Only the key is needed to ask questions.
cat > .env <<'EOF'
ANTHROPIC_API_KEY=sk-ant-...
SEC_CONTACT_EMAIL=you@example.com      # only to re-fetch; SEC requires a real contact
EOF

python ui.py                 # a multi-turn web UI on :8000, stdlib only
python cli.py "which firms have the most drug shortages"
python cli.py "what is the remedy if a supplier delivers late"
python cli.py "how many recalls does Pfizer have and what does its 10-K say about manufacturing risk"
```

`data.build` is the only build step: snapshot → SQLite → BM25 index → entity mentions →
entity graph. It is offline and free because the extraction cache is committed; a chunk the
cache has never seen is the only thing that costs anything, and there are none until the
corpus changes.

Three inputs are committed and everything else is derived from them:

| | | |
|---|---|---|
| `data/sources/*.json.gz` | 5.5 MB | the openFDA snapshot |
| `data/corpus/**/*.txt` | — | 6 SEC documents |
| `data/extractions.json` | 1.0 MB | entity extraction, 884 model calls, cached by chunk hash |
| `data/supply_qa.db` | derived | rebuilt by `data.build` in seconds — not committed |
| `data/sessions.db` | runtime | conversation history — not committed |

Re-fetching is rarely needed — `data/raw_html/` is committed, so a clean clone builds with
no network at all. When you do refresh, SEC's fair-access policy requires a real contact
address in the User-Agent, and it has to be **yours**: there is no default, by design.

```bash
echo "SEC_CONTACT_EMAIL=you@example.com" >> .env
python -m data.fetch_fda                        # openFDA -> data/sources/*.json.gz
python -m data.fetch_docs filings               # EDGAR   -> data/raw_html/ + data/corpus/
python -m data.build                            # rebuild everything from the new source
```

## Testing and evals

Two separate things, deliberately not merged.

**`pytest -q`** — 433 tests, offline, no key, ~3s. It pins the *contract* around each model
call: that a refusal maps to the right exception, that a provider outage is never reported as
a refusal, that a hallucinated metric cannot be constructed, that a failed node's dependents
are skipped rather than run unscoped. A fake client is injected, so this runs on a plane.

**`python -m eval.run_all`** — scores what the models actually *decide*. Non-deterministic,
costs money, and allowed to score 94% rather than pass or fail. Conflating the two gives you
a suite you cannot run offline and an eval you are tempted to weaken until it is green.

```bash
python -m eval.run_all --free     # entity linker + retrieval: deterministic, free, CI-able
python -m eval.run_all            # all six suites
TRIAGE_MODEL=claude-opus-5 python -m eval.run_all    # pin every node to one model
```

| suite | what it measures | needs a key |
|---|---|---|
| `run_entities` | surface → firm id; when to stop guessing and ask (`--sweep` re-measures the threshold) | no |
| `run_docs` | recall@k across both retrieval shapes, and that scoping actually scopes | no |
| `run_gate` | guardrails, scope, and multi-turn reframing across 12 conversations | yes |
| `run_planner` | DAG shape — node kinds, counts, and above all **edges** | yes |
| `run_sql` | plan correctness, refusal when the catalogue can't answer, repair rounds | yes |
| `run_synth` | that no figure in the answer passed through a model | yes |
| `run_e2e` | the handoffs — where a five-agent pipeline actually breaks | yes |

Models are chosen per node from these numbers rather than by taste: the planner, SQL agent
and synthesiser score 100% on Haiku 4.5, because each is a constrained extraction into a
closed schema with validation behind it. The gate is not — it makes an open-ended scope
judgement with nothing downstream to catch a wrong call — so it runs on a stronger model.
See `NODE_MODELS` in `triage/llm.py`.

## Scaling

Two components were O(everything) and would have died quietly rather than loudly. Both are
now bounded, and both have a free deterministic eval so the fix cannot silently regress.

**The catalogue does not fit in a prompt forever.** At 19 metrics it serialises to ~1.3k
cached tokens and stuffing is correct — retrieval over 19 items adds a hop whose failure
mode is unrecoverable. That stops being true quickly:

| scale | entries | prompt |
|---|---|---|
| this repo | 69 | 5 KB · ~1.3k tokens |
| a warehouse mart | 570 | 41 KB · ~10k tokens |
| 100 tables / 1,000 columns | 1,700 | 124 KB · ~31k tokens |
| enterprise semantic layer | 6,700 | 488 KB · ~122k tokens |

Above `STUFF_BELOW_ENTRIES`, `triage/catalog_index.py` selects a slice instead — and the
shape matters more than the ranking. Top-k over metrics returns a set that may not be a
**query**: a plan is a connected subgraph, so a metric fixes the grain and every dimension
and filter must be reachable from it across FK edges. Selection is retrieve → take the grain
→ close over the schema graph → pin `firm_id` (the entity handoff is a filter on it, so a
slice without it makes correct plans inexpressible). Today: 43% of the full prompt at **100%
recall**, measured by `eval/run_catalog_index.py --sweep`.

This is safe only because everything downstream still validates. A slice missing the needed
metric produces a *refusal*, never a wrong number — the degradation is visible instead of
silent, which is the whole reason the trade is acceptable.

**The entity linker was a full scan.** Every mention scored against every firm:

| entities | full scan | with blocking |
|---|---|---|
| 1,440 | 0.02 s | 0.002 s |
| 500,000 | 6.7 s | 0.002 s |
| 5,000,000 | 67 s | 0.002 s |

Candidates are now generated before they are scored, from three inverted indexes — because
the block must be a *superset* of everything that could match, and the three ways a match
happens are structurally different: exact and prefix matches share whole tokens, typos share
character trigrams but not tokens, and an initialism ("GSK" for "glaxo smith kline") shares
neither. 59 candidates scored instead of 1,440, verdicts unchanged (`run_entities` still
29/29), and the work is bounded by `MAX_CANDIDATES_SCORED` rather than by corpus size.

## Extending it

Each of these is a one-file change, because the boundaries were drawn to make it one:

- **A new metric or dimension** — add it to `catalog.py`. It becomes reachable from natural
  language, retrievable by the catalogue index, and enforceable by the compiler on the next
  call. There is no second list, and no prompt to update.
- **A new executor** (a warehouse, an API, a vector store) — add a `kind` to `PlanNode` and
  a branch in `Executor._run_node`. The planner is told about executors in prose and knows
  nothing about their internals, so it is one paragraph and one case.
- **A new entity type** (drug, NDC, site) — the linker's staged cascade is generic over
  tokens; what changes is the corpus it indexes. Identifiers are matched by FORMAT and never
  fuzzed, which is why they are a different strategy rather than a tuned threshold.
- **A different model per node** — `NODE_MODELS` in `triage/llm.py`, or `TRIAGE_MODEL_<NODE>`
  in the environment. The evals are what tell you whether it holds.
- **A real embedder** — `Retriever(embed_fn=...)` for documents; `catalog_index.rank` is the
  equivalent seam for the semantic layer. Both are offline by default so plan generation
  carries no second network dependency.

## Design spine

- **Compiled query plans, not LLM-authored SQL.** The model fills a *typed* `QueryPlan`
  referencing only governed metric names; a deterministic compiler emits the SQL. A
  hallucinated column is structurally impossible (`Enum` closed over the catalogue +
  `extra="forbid"`), not caught after the fact. → `triage/plan.py`, `triage/compiler.py`
- **Four semantic checks the schema can't do**: join-path reachability, **fan-out
  detection** (the double-counting bug), filter-type compatibility, citation existence.
  → `triage/semantic.py`
- **Hybrid retrieval, fused by rank not score.** BM25 (SQLite FTS5) for exact clause and CFR
  citation matching, dense LSA vectors for semantic recall, combined with Reciprocal Rank
  Fusion. RRF uses rank position only, so BM25's unbounded scores and cosine's `[-1,1]` never
  have to be made commensurable — the step that usually breaks hand-rolled hybrid search.
  → `triage/retrieval.py`
- **Nothing is hand-curated.** No list of legal suffixes, industry words, stopwords, or
  keyword→metric mappings anywhere. Every vocabulary is derived from the data that needs it:
  firms are clustered by IDF over the observed names, the dose-form vocabulary is read from
  the feed's own `dosage_form` column, retrieval stopwords are learned from chunk frequency,
  and metric selection scores against the catalogue's own descriptions. A regression test
  fails if a curated org vocabulary reappears. → `triage/entities/resolver.py`
- **Type-dispatched entity resolution.** Identifiers (NDC, recall number) are matched by
  FORMAT and never fuzzed — a one-character difference is a different product. Organisations
  are clustered. One strategy across all types is the actual mistake. → `triage/entities/`
- **Five agents, and the boundaries between them are the design.** A question goes
  gate → linker → planner → {SQL | documents} → synthesis, and each node is denied
  information it does not need. The planner knows the *boundary* between the two executors
  and nothing about columns; the SQL agent has the full catalogue and no conversation; the
  gate has neither and never touches the database. Widening any of those is how a component
  starts quietly duplicating another. → `triage/planner.py`, `triage/sql_agent.py`
- **A typed dependency DAG, not a list of subquestions.** "Which firms have the most
  recalls, and what do their filings say about manufacturing risk" is one node feeding another:
  the document search cannot start until the ranking names the firms. Nodes with no edge
  between them run concurrently; a `depends_on` edge carries the upstream rows down so the
  document search is *scoped* to those firms. Run that unscoped and you get a fluent,
  well-cited answer about the wrong companies. → `triage/planner.py`, `triage/executor.py`
- **The model never writes a number.** Synthesis emits prose with `{{table:node_id}}`
  placeholders; the real rows are substituted from executor state. Four validation layers
  exist to stop the system computing a wrong number, and a synthesiser that retypes results
  into a sentence would hand that back — a model that can copy `195` can copy `159`. Every
  `[chunk_id]` is checked against what retrieval actually returned, and invented ones are
  stripped. → `triage/synthesizer.py`
- **It stops and asks rather than guessing.** A mention matching nothing, matching two firms
  equally well, or matching poorly becomes a question to the user, recorded in the session
  with the agent that raised it. Guessing there produces a confident answer about the wrong
  company that nothing downstream can detect. → `triage/entities/linker.py`
- **The deterministic core is still deterministic.** The compiler, the four semantic checks,
  the catalogue-closed types and RRF fusion have no model in them, and that is exactly why
  they can be trusted to catch one. The model fills a typed plan; everything after is a pure
  function of it.

## What the real data changed

Moving off synthetic data broke assumptions that had gone unnoticed, and each fix is a real
capability rather than a cosmetic one:

- **`shortage_reason` is NULL for 1,192 of 1,624 records.** Missingness is preserved rather
  than coalesced, because "FDA published no reason" and "the reason was blank" are different
  facts. `_cell` renders NULL as `—` so it is visible in an answer.
- **Two date formats.** Shortages use `MM/DD/YYYY`, enforcement uses `YYYYMMDD`. Both
  normalise to ISO-8601; anything unparseable becomes NULL rather than a wrong epoch.
- **Firm names are genuinely messy.** `Hospira, Inc., a Pfizer Company` and `Pfizer Inc.` are
  distinct registrants sharing a parent that FDA states only in prose. 1,777 surface forms
  resolve to 1,440 firms; 218 firms had more than one spelling. Hospira alone appears six
  ways, including four different spellings of its parent clause.
- **A hand-written suffix list was measurably incomplete.** Token frequency over the real
  names surfaced `dba` (5.6%), `compounding` (3.4%), `pharmacy` (6.3%), `specialty` and
  `holdings` — all boilerplate, none of which anyone thought to write down. That is why the
  vocabulary is derived rather than listed.
- **No feed ever writes the bare name people use.** Every observed surface carries a legal
  suffix, so "Hospira" matches nothing by string lookup. The identifying tokens are derived
  per firm from IDF, relative to the most distinctive token in each name.
- **Ambiguous firm names cause confident wrong answers.** A real registrant is named
  *Contract Pharmaceuticals Limited Canada*, reducing to `contract`; the phrase "what does
  its **contract** say" matched it and scoped the query to the wrong firm. Anchors are
  filtered by corpus-derived distinctiveness rather than a blocklist.
- **`shortages` and `recalls` are siblings with no edge between them.** They share no key
  beyond the firm, so `shortage_count by classification` is refused by the fan-out check
  instead of silently double-counting. That refusal is correct, and it is tested.

## Known limitations

Stated plainly rather than left to be discovered:

- **No identity, so no authorisation.** The system is personaless — every question is asked
  by the same anonymous user. There is no RBAC, no ABAC, no row-level security, and no rule
  that a contract visible to legal is not visible to a supplier manager. `compiler.compile`
  accepts an `rbac_denied_tables` argument and `PolicyDenied` is a typed outcome, but nothing
  passes it: a hook, not a feature. Table-level denial is the easy half — document retrieval
  would need per-chunk filtering applied BEFORE fusion, or a passage the user may not see
  still shapes the ranking of the ones they may.
- **No reranker.** Retrieval is BM25 + MiniLM sentence embeddings fused with RRF. RRF is rank *fusion*, not
  reranking: nothing rescores the fused candidates against the question, so top-of-list
  precision is whatever the two retrievers agreed on. A cross-encoder over the top ~50 is the
  standard next step; it is absent because there is no labelled relevance data here to show
  it helped.
- **Structured logs, but no monitoring.** `triage/core/obs.py` emits one JSON object per
  line to stderr — `llm.call` (node, ms, tokens, cache reads), `node.run`, `question.start`
  and `question.done` — correlated by a per-question `qid`. Nothing aggregates or alerts on
  them: no dashboards, no SLOs, no error budget. A quality regression would be caught by a
  person or not at all.

  ```
  python cli.py "how many recalls does Hospira have" 2>run.log
  jq -s 'map(select(.event=="llm.call")) | {calls: length,
         in: (map(.input_tokens)|add), out: (map(.output_tokens)|add)}' run.log
  ```

  `TRIAGE_LOG=off` silences them; `TRIAGE_LOG=path` appends to a file. Answers go to stdout
  and logs to stderr, so piping output stays clean.
- **Evals are not regression testing, and the instrument itself is unversioned.** The nine
  suites assert hand-written cases at a point in time. Nothing persists a result, so no run is
  ever compared against the last one; nothing measures latency or throughput; and there are no
  static gates — `eval/harness.py` never exits non-zero, so a collapse would print and pass.

  Worse than the missing history is that the measuring instrument moves. Neither the case
  files (`eval/*_cases.py`) nor the methodology — which checks a suite applies, defined in
  `eval/run_*.py` — carries a version. Adding a case changes the denominator; editing a
  predicate changes what the score means. "74/74" this week and "74/74" last week may not be
  describing the same measurement, and nothing would reveal that.

  Real regression testing here needs: a results database keyed by commit, the case set and
  check definitions versioned and stored *with* each result, per-task accuracy thresholds, and
  latency and throughput budgets that fail the build. There is no CI config at all, and the
  five suites that would catch a *model* regression (gate, planner, sql, synth, e2e) make live
  calls, so they run when someone remembers — exactly where such a regression hides. The
  deterministic three prove the compiler still compiles and say nothing about routing.
- **No LLM-as-judge, on purpose.** Every scoring predicate is deterministic — `check(...)` on
  whether the plan filtered on the resolved id, whether a figure was retyped rather than
  substituted, whether a citation is one retrieval actually returned. Every `Claude(...)` in
  `eval/` is the system under test, never a scorer.

  This is a deliberate trade. A model judge makes scores cheap to write and hard to compare,
  because the judge becomes part of the instrument: its prompt and model version have to be
  recorded alongside every result and versioned in the same store, or a score movement cannot
  be attributed to the system rather than to the judge. That cost is worth paying for
  open-ended answer quality, which nothing here currently measures — and if a judge is added,
  the versioning belongs in place *before* the first judged run, not after.
- **No UAT.** The HITL path works and has never been used: 192 mentions sit at
  `pending_sme` and **zero** have ever been adjudicated by a person. No domain expert has
  reviewed a single answer, so every quality claim here is the system marking its own
  homework against cases I wrote — and whether "Endo" resolved to the right registrant is
  not my judgement to make.
- **The snapshot has no history.** The two sources used to be on unrelated clocks — the EX-10
  supply agreements were filed 2001–2006 against a shortage feed beginning in 2012 — and
  those documents have been removed rather than caveated. What is left overlaps: filings
  2012–2025, feeds running to 2026. The guard that caught the gap stays, because the next
  document set added here could reintroduce it silently.

  Both feeds are cut mid-2026, so the newest year holds about eight months against full prior
  ones; that is warned about deterministically, after synthesis, because the SQL agent is
  told and the synthesiser never sees the catalogue. What CANNOT be fixed here is that the
  schema is a single overwritten snapshot with no as-of dimension: you cannot ask what the
  shortage list looked like in March, and no caveat makes that answerable.
- **The catalogue is unversioned.** `catalog/catalog.yaml` is editable without touching code,
  which is the point — but it carries no version and has no migration path. Renaming a metric
  silently invalidates every stored plan and eval case naming it, and nothing detects the
  mismatch.
- **No FDA warning letters yet.** FDA's CDN (Akamai) blocks repeat crawlers, returning a
  10-byte `Not found.` page that is *not* a genuine 404. The block persisted across a
  45-minute cooldown. `data/fetch_docs.py` detects the signature explicitly, stops rather
  than hammering, and resumes from cache — but the corpus currently has zero letters. The
  compliance-dashboard API requires credentials. This is the weakest part of the pipeline.
- **The dense retriever is small, and degrades rather than fails.** `all-MiniLM-L6-v2`
  was chosen on measurement, not preference: on six paraphrased questions it beats the LSA it
  replaced (`bm25+minilm` 3/6 vs `bm25+lsa` 1/6 at recall@10, where fusing LSA was *worse*
  than BM25 alone). Chunk vectors are computed at build time and committed, so only the query
  needs the model — but a clone without `sentence-transformers` silently falls back to LSA and
  answers paraphrases worse. The eval sees that; nothing else announces it.
- **The corpus is thin.** 6 documents and 207 chunks, one genre, six registrants. Sole-source
  language appears in 3 chunks, so some questions have very few correct targets — and with a
  corpus this small the retrieval eval cannot separate BM25 from the embedder.
- **Risk-factor extraction is imperfect.** Item 1A boundaries vary across registrants; the
  extractor picks the widest valid span and filters to supply-bearing paragraphs, but some
  non-risk prose (executive bios, R&D spend) survives into the index.
- **One known bad merge.** "Pharmacy Innovations" and "Health Innovations Pharmacy, Inc"
  resolve to one firm. They share every token and most trigrams, so no unsupervised signal
  available here separates them; splitting them needs a supervised pass or an external
  identifier (FEI, DUNS) that the feeds do not carry. One error in ~216 multi-member clusters.
- **Decomposition is measured narrowly.** The planner is scored on the cases in
  `eval/planner_cases.py`, not on a broad question set, and every case is one I wrote. A
  question whose shape is outside them may decompose into the wrong waves, and nothing here
  would catch it.

## Layout

Three packages, split by *when* they run. `docs/MODULE_MAP.md` is generated from the
import graph and `tests/test_module_map.py` fails the suite if anything drifts — including
if `build` or `core` ever imports LangGraph, torch or transformers.

```
data/fetch_fda.py      openFDA pull -> data/sources/*.json.gz  (network; rarely run)
data/fetch_docs.py     EDGAR documents -> data/corpus/         (network; rarely run)
data/ingest.py         snapshot -> SQLite                      (the only DB writer)
data/build.py          the whole offline build, end to end
data/audit.py          what the data does and does not support, as queries

catalog/catalog.yaml   metrics, dimensions, filters, joins — data, not code

triage/core/           both paths: catalogue, db, llm, prompts, entity linker,
                       retrieval, the entity graph, structured logs
triage/build/          offline only: doctree, extraction, mentions, firm
                       clustering, normalisation, ontology
triage/serve/          per question: gate, planner, sql agent + compiler +
                       semantic checks, docs agent, synthesizer, and the
                       LangGraph pipeline and conversation graphs

cli.py                 ask a question; get the answer, citations, plan and trace
```

## Sources and licensing

FDA and SEC outputs are US-government works in the public domain, so the committed snapshot
is redistributable. openFDA data is not for clinical decision-making. The snapshot was taken
2026-08-27; `update_date` on individual FDA records reflects their own currency.
