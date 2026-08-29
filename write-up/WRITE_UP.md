**Imroz Khan — Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain Risk & Optimization)**

# Supply Q&A — answering across FDA records and the contracts behind them

## 1. Problem & domain

A supply-chain analyst asking *"which suppliers are failing us, and what does our contract let
us do about it"* must cross two sources that share no key: FDA publishes what happened (1,624
shortages, 17,897 recalls, 1,440 firms), the contracts and 10-K risk disclosures say what may
be done about it (20 documents, 924 passages). Neither half answers the question, and the join
between them is a company name written five different ways by feeds that never coordinated.

**Why agentic, not a single call or a classical model.** A classical model is the wrong shape:
this is retrieval and aggregation over data that already contains the answer, not prediction.
A single long-prompt call is wrong for a different reason — one question needs a *variable*
amount of work, and which work is not knowable in advance. "How many recalls does Hospira
have" is one aggregate. "Which firms have the most shortages and what do their contracts say
about termination" is an aggregate *whose result determines what to retrieve next*. That
dependency is the problem structure; a system that cannot represent it must guess the order or
run both halves unscoped — which retrieves termination clauses for the wrong companies and
reads perfectly well while doing it.

## 2. Approach & algorithm decisions

**A custom typed DAG, not LangGraph or CrewAI.** LangGraph was the serious alternative and it
would have worked — it handles model-authored graphs perfectly well via `Send` and conditional
edges, so "it is for static graphs" would be a false reason. The real one is that its
distinguishing value is *durable resumable state*, and a question here lives ten seconds and is
discarded. What I actually needed at the model boundary was validation — cycles, self-edges,
dangling edges, duplicate ids and unknown executors rejected at parse time, eight checks in
all — and LangGraph does not write those; I would have written every one regardless. What
remained was a topological walk and a thread pool: 171 lines. The trade-off is real and I own
it: parallel fan-out, retries, HITL interrupts and the trace are all mine to maintain, ~400
lines a framework would have shipped. CrewAI and AutoGen I rejected earlier and more firmly —
both model agents as conversational peers, and free-form inter-agent chat is precisely the
failure mode I wanted structurally impossible.

The argument nearly broke on the human-in-the-loop path, which IS a resume point: answering
"which Abbott did you mean?" used to re-run the whole pipeline, four model calls to apply one
word. The gate now decides whether a reply answers the open question and which option it
picked, and that choice becomes a resolved id directly. The gate still runs first, so "never
mind, show me shortages instead" keeps working.

**Five agents, split where the INFORMATION changes**, not by task tidiness. Each boundary
exists because the next agent needs something the previous one could not have: **gate**
(guardrails, scope and reframing merged — all three are one judgement about a question in a
conversation); **linker** (surfaces to firm ids; not a model call, staged matching with an
explicit `pending_sme` outcome — a model that resolves entities *and* plans resolves them
differently in each plan); **planner** (one question into a typed `{sql | docs}` DAG, knowing
the executor boundary and **nothing about columns** — give it the catalogue and it starts
writing plans it cannot validate); **sql / docs executors** (the only agents with column
definitions and the corpus); **synthesizer** (prose only). Why not fewer: folding the planner
into the SQL agent loses the docs route. Why not more: I tried a separate reframer and a
separate scope check — both re-read the same conversation and neither knew anything the gate
did not.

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

**Silent-failure surface.** A hallucinated metric is impossible (closed enum); a plan
filtering a firm's *name* instead of its resolved id returns 0 rows for a firm with 161
recalls (a dedicated check); a fabricated citation is stripped against what retrieval
returned; a double-counted aggregate is the fan-out check. Not covered: **agreement between
nodes** — two nodes can each be right about different companies and synthesis will not notice.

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
  makes scores cheap to write and impossible to compare, because the judge becomes part of the
  instrument: its prompt and model version must be stored with every result, or a score
  movement cannot be attributed to the system rather than the judge. Worth paying for
  open-ended answer quality, which nothing here measures — with the versioning in place
  *before* the first judged run.
- **No UAT.** 192 mentions sit at `pending_sme`, **zero** adjudicated. No domain expert has
  reviewed an answer, so every quality claim here is the system marking its own homework.
- **No reranker.** BM25 + local LSA fused with RRF — rank *fusion*, not reranking: nothing
  rescores the fused candidates, so top-of-list precision is whatever the two retrievers
  agreed on. A cross-encoder over the top ~50 is the next step, absent because there is no
  labelled relevance data here to show it helped.
- **Structured logs, but no monitoring.** Every call, node and question emits a JSON line —
  latency, tokens, cache reads, outcome — correlated across the executor's threads. Nothing
  ships, aggregates or alerts on them: no dashboards, no SLOs, no error budget.
- **Entities link for companies and little else.** ORG 312 of 1,398 mentions; DRUG 8 of 251 —
  documents write brand names, the tables hold molecules. A drug question across contracts
  cannot be scoped and falls back to corpus-wide retrieval.
- **The catalogue is unversioned.** Editable without touching code, which is the point, but
  renaming a metric silently invalidates every stored plan and eval case naming it.
