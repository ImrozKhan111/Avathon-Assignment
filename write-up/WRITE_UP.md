**Imroz Khan — Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain Risk & Optimization)**

# Supply Q&A — answering across FDA records and the contracts behind them

## 1. Problem & domain

A supply-chain analyst asking *"which suppliers are failing us, and what does our contract let
us do about it"* must cross two sources that share no key: FDA publishes what happened (1,624
shortages, 17,897 recalls, 1,440 firms), the contracts and 10-K risk disclosures say what may
be done about it (20 documents, 924 passages). Neither half answers the question, and the join
between them is a company name written five different ways by feeds that never coordinated.

**Why agentic, not a single call or a classical model.** A classical model is the wrong
shape: this is retrieval and aggregation over data that already holds the answer, not
prediction. A single long-prompt call fails differently — one question needs a *variable*
amount of work and which work is not knowable in advance. "How many recalls does Hospira
have" is one aggregate; "which firms have the most shortages and what do their contracts say
about termination" is an aggregate *whose result determines what to retrieve next*. A system
that cannot represent that dependency must guess the order or run both halves unscoped —
which retrieves termination clauses for the wrong companies and reads perfectly well.

## 2. Approach & algorithm decisions

**Orchestration: I built it, then tested my objections and migrated.** The first version was
a custom DAG walk and a hand-rolled human-in-the-loop, on three reasons for skipping
LangGraph. Two were wrong, which I found by running it rather than reasoning about it:
`Send` plus a dispatcher loop handles a dependency chain of ANY depth (measured on three
waves: correct order, peak concurrency 3, 0.77s against a 0.75s serial floor), and
`interrupt()` with a SQLite checkpointer resumes a paused run across a process restart —
something the hand-rolled version could not do at all. The third reason survives: LangGraph
validates its own STATE, not a plan a model produced, so the eight DAG checks and the six SQL
layers were mine either way. So the walk and the pause are the library's now and the
validation is not, which is the correct split. CrewAI and AutoGen I rejected and still do:
both model agents as conversational peers, and free-form inter-agent chat is exactly the
failure mode I wanted structurally impossible. The cost paid is real — 24 transitive packages
onto a stack of four — so LangGraph is confined to `serve`, and a test walks the import graph
to keep the offline build on its original four. One behaviour could not be handed over:
`Command(resume=...)` delivers the reply straight to the paused node, so "never mind, show me
shortages instead" would reach the linker as a choice of firm. The resumed node asks the gate
what the reply IS, and applies it only when the reply names the option it claims — offered two
Abbotts, "Abbott Molecular" was read as the first and would have returned the wrong company's
recalls.

**Five agents, split where the INFORMATION changes**, not by task tidiness — each boundary
exists because the next agent needs something the previous one could not have. The **gate**
merges guardrails, scope and reframing, because all three are one judgement about a question
in a conversation. The **linker** is not a model call: staged matching with an explicit
`pending_sme` outcome, kept separate because a model that resolves entities *and* plans
resolves them differently in each plan. The **planner** turns one question into a typed
`{sql | docs}` DAG knowing the executor boundary and **nothing about columns** — give it the
catalogue and it starts writing plans it cannot validate. The **sql / docs executors** are the
only agents with column definitions and the corpus, and the **synthesizer** writes prose only.
Why not fewer: folding the planner into the SQL agent loses the docs route. Why not more: a
separate reframer and a separate scope check both re-read the same conversation and knew
nothing the gate did not.

**Constrained generation, and the model never writes SQL.** Every agent fills a pydantic model
that is also the JSON Schema it is constrained to; metric and column names are `Enum`s built
from the catalogue at import, so a hallucinated metric is not a wrong answer but a token the
sampler cannot emit. Parsing free text and validating afterwards converts the same error into
a retry. The SQL agent fills a typed plan and a deterministic compiler turns it into
parameterised SQL, with six layers between the two — schema, pydantic, semantic checks,
resolved-entity check, compiler, `EXPLAIN`. This is what the design rests on: the expensive
failure is not a malformed query, it is a well-formed one that quietly counts the wrong rows.

## 3. Results & error analysis

Nine evaluation suites. Deterministic: linker **29/29**, document retrieval **18/18**,
catalogue retrieval **74/74** plus 7/7 on questions that never name the column they need.
Against Haiku 4.5: planner **60/60**, SQL agent **55/55**, gate **34/39** guardrails and
**50/52** conversations. 400 unit tests, ~3s, offline.

**Three bugs evaluation caught that review did not.**

- *Fan-out.* Counting firms grouped by a shortages column reported **1,624 firms where there
  are 1,440** — Hospira counted once per shortage. Right order of magnitude, no error,
  invisible in review. Now refused by a cardinality check on the join graph, with the correct
  composed measure named in the refusal.
- *Silent row loss.* An unconditional `INNER JOIN` turned "20 documents" into "6" once a
  breakdown was added, because 14 warning letters have no registrant. Adding a breakdown
  changed the total, which a breakdown must never do.
- *Unguessable literals.* The model wrote `status = 'ongoing'` and got zero rows — which reads
  exactly like a true absence. The prompt now carries complete value lists for low-cardinality
  columns; `availability` contains both `Unavailable` and `Unvailable`, the feed's own typo.

**Silent-failure surface.** A hallucinated metric is impossible (closed enum); filtering a
firm's *name* instead of its resolved id returns 0 rows for a firm with 161 recalls (a
dedicated check); a fabricated citation is stripped against what retrieval returned; a
double-counted aggregate is the fan-out check. Not covered: **agreement between nodes** — two
nodes can each be right about different companies and synthesis will not notice.

## 4. Production & limitations

**Production — cost.** One question is 1 gate + 1 planner + N executor calls; a real two-node
run measured 7,012 input tokens with **5,007 served from cache**. The catalogue is 8.8k
characters stuffed today; past ~100 tables `catalog_index` retrieves a connected subgraph —
**77–87% smaller** on a synthetic 100-table schema. Updating the semantic layer means editing
`catalog/catalog.yaml`, not code.

**Limitations, in the order I would fix them.**

- **No identity, so no authorisation.** Personaless — no RBAC, ABAC or RLS, and no rule that a
  contract visible to legal is not visible to a supplier manager. `compiler.compile` takes
  `rbac_denied_tables` and `PolicyDenied` is a typed outcome, but nothing passes it: a hook,
  not a feature. Table denial is the easy half; retrieval needs per-chunk filtering *before*
  fusion, or a passage the user may not see still shapes the ranking of the ones they may.
- **Evals are not regression testing, and the instrument itself is unversioned.** The suites
  assert hand-written cases at a point in time. Nothing persists a result, so no run is
  compared against the last; nothing measures latency or throughput; and there are no static
  gates — the harness never exits non-zero, so a collapse would print and pass. Worse, the
  measuring instrument moves: neither the CASES nor the METHODOLOGY carries a version, so
  adding a case changes the denominator and editing a predicate changes what the score means,
  and "74/74" this week and last may not describe the same thing. Real regression testing
  needs a results database keyed by commit, versioned case sets and check definitions stored
  with each result, per-task accuracy thresholds, and latency and throughput budgets that fail
  the build. No CI runs any of it, and the five suites that would catch a *model* regression
  make live calls, so they run when someone remembers — exactly where such a regression hides.
- **No LLM judges — deliberately.** Every scoring predicate is deterministic. A model judge
  becomes part of the instrument: its prompt and version must be stored with every result, or
  a score movement cannot be attributed to the system rather than the judge. Worth paying for
  open-ended answer quality, which nothing here measures.
- **No UAT.** 192 mentions sit at `pending_sme`, **zero** adjudicated — every quality claim
  here is the system marking its own homework.
- **Retrieval stops at fusion, and entities stop at companies.** RRF is rank *fusion*, not
  reranking — nothing rescores the fused candidates, and a cross-encoder is absent because
  there is no labelled relevance data here to show it helped. ORG links 312 of 1,398 mentions;
  DRUG 8 of 251, because documents write brand names and the tables hold molecules, so a drug
  question across contracts falls back to corpus-wide retrieval.
- **Structured logs, but no monitoring.** Every call, node and question emits a JSON line —
  latency, tokens, cache reads, outcome, one correlation id. Nothing ships, aggregates or
  alerts on them: no dashboards, no SLOs, no error budget.
- **The two sources are on unrelated clocks, and the snapshot has no history.** Every supply
  agreement was filed 2001–2006; the shortage feed does not begin until 2012, six years after
  the newest contract. So "Hospira has 195 shortages and its contract says X about
  termination" joins a 2026 fact to a document predating the entire feed — fair evidence of
  what these agreements typically say, wrong if read as the terms governing that shortage.
  Both feeds are also cut mid-2026, so the newest year holds about eight months against full
  prior ones. Both are now warned about deterministically, after synthesis, because the SQL
  agent is told and the synthesiser never sees the catalogue. What cannot be fixed here: the
  schema is a single overwritten snapshot with no as-of dimension, so "what did the shortage
  list look like in March" is unanswerable and no caveat makes it otherwise.
- **The catalogue is unversioned.** Renaming a metric silently invalidates stored plans.
