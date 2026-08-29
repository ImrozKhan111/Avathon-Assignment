**Imroz Khan — Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain Risk & Optimization)**

# Supply Q&A — answering across FDA records and the contracts behind them

## 1. Problem & domain

A supply-chain analyst asking *"which suppliers are failing us, and what does our contract let
us do about it"* has to cross two sources that share no key. FDA publishes what happened —
1,624 shortage records, 17,897 recalls, across 1,440 firms. The contracts and 10-K risk
disclosures say what may be done about it — 20 documents, 924 retrievable passages. Neither
half answers the question, and the join between them is a company name written five different
ways by feeds that never coordinated.

**Why agentic rather than a single LLM call or a classical model.** A classical model is the
wrong shape: this is not prediction, it is retrieval and aggregation over data that already
contains the answer. A single long-prompt call is the wrong shape for a different reason —
one question needs a *variable* amount of work, and which work is not knowable in advance.
"How many recalls does Hospira have" is one aggregate. "Which firms have the most shortages
and what do their contracts say about termination" is an aggregate *whose result determines
what to retrieve next*. That dependency is the problem structure, and a system that cannot
represent it must either guess the order or run both halves unscoped — which retrieves
termination clauses for the wrong companies and reads perfectly well while doing it.

## 2. Approach & algorithm decisions

**Orchestration: a custom typed DAG, not LangGraph or CrewAI.** LangGraph was the serious
alternative and I rejected it for one reason: my graph is *produced by a model per question*,
not authored once. LangGraph's value is a durable, hand-drawn state machine; here the node
set, the edges, and the executor each node addresses are all model output that must be
validated before anything runs. What I needed was a strict schema at that boundary — cycles,
dangling edges and unknown executors rejected at parse time — and a topological walk. That is
~150 lines. The trade-off I accepted is real: no built-in persistence, no checkpointing, no
visual debugger. I built the trace instead. CrewAI and AutoGen I rejected earlier — both model
agents as conversational peers, and free-form inter-agent chat is precisely the failure mode
I wanted structurally impossible.

**Decomposition: five agents, split where the INFORMATION changes.** Not by task tidiness.
Each boundary exists because the next agent needs something the previous one could not have:

- **gate** — guardrails, scope, and conversational reframing. Merged deliberately: all three
  are one judgement about a question in the context of a conversation, and splitting them
  meant two calls reading the same history.
- **linker** — surfaces to firm ids. Not a model call; staged matching with an explicit
  `pending_sme` outcome. Kept separate because a model that resolves entities *and* plans
  will resolve them differently in each plan.
- **planner** — one question into a typed `{sql | docs}` DAG. Knows the boundary between
  executors and **nothing about columns**; giving it the catalogue would make it start writing
  plans it cannot validate.
- **sql / docs executors** — the only agents with column definitions and the corpus.
- **synthesizer** — prose only. Every figure is substituted from executor state after the
  call, so no number in an answer has passed through a model.

Why not fewer: folding the planner into the SQL agent loses the docs route. Why not more: I
tried a separate reframer and a separate scope check; both re-read the same conversation and
neither had information the gate lacked.

**Constrained generation over parsing.** Every agent fills a pydantic model that is also the
JSON Schema it is constrained to. Metric and column names are `Enum`s built from the catalogue
at import, so a hallucinated metric is not a wrong answer — it is a token the sampler cannot
emit. The alternative, parsing free text and validating after, converts the same error into a
retry.

**The model never writes SQL.** It fills a typed plan; a deterministic compiler turns it into
parameterised SQL. Six layers stand between the two — schema, pydantic, semantic checks,
resolved-entity check, compiler, `EXPLAIN`. This is the decision the whole design rests on:
the expensive failure is not a malformed query, it is a well-formed one that quietly counts
the wrong rows.

## 3. Results & error analysis

Nine evaluation suites; the deterministic ones gate every commit. Entity linker **29/29**,
document retrieval **18/18 checks / 10 cases**, catalogue retrieval **74/74**, plus 7/7 on
questions that never name the column they need. Against Haiku 4.5: planner **60/60**, SQL
agent **55/55 checks / 19 cases**, gate **34/39** guardrails and **50/52** conversations. 383
unit tests.

**Where it fails, and what those failures taught me.** Three found by evaluation, not review:

- *Fan-out.* Counting firms grouped by a shortages column reported **1,624 firms where there
  are 1,440** — Hospira counted once per shortage. Right order of magnitude, no error,
  invisible in review. Now refused by a cardinality check on the join graph, with the correct
  composed measure named in the refusal.
- *Silent row loss.* An unconditional `INNER JOIN` turned "20 documents" into "6" when a
  breakdown was added, because 14 warning letters have no registrant. Joins are now derived
  as `LEFT`, which is provably never worse once fan-out is refused.
- *Unguessable literals.* The model wrote `status = 'ongoing'` and got zero rows — which reads
  exactly like a true absence. The prompt now carries complete value lists for low-cardinality
  columns. `availability` holds both `Unavailable` and `Unvailable`, the feed's own typo; no
  model invents that.

**Where it still fails.** The gate refuses `DROP`-shaped strings as injection even though they
are inert (structurally moot, left alone). DRUG entities link at 8/251 — documents write brand
names, the tables hold molecules. And the replan loop detects *empty* results, not *irrelevant*
ones: retrieval that returns the wrong passages confidently is not caught.

**Silent-failure surface, and detection.** Named explicitly because it is the risk of this
architecture: a hallucinated metric (impossible — closed enum); a plan filtering a firm's
*name* instead of its resolved id, returning 0 rows for a firm with 161 recalls (a dedicated
check); a fabricated citation (checked against what retrieval returned, stripped if absent); a
double-counted aggregate (the fan-out check). What is **not** covered is agreement between
nodes: two nodes can each be right about different companies and the synthesis will not
notice.

## 4. Production & limitations

**Production — cost and the catalogue.** Each question costs 1 gate + 1 planner + N executor
calls; the gate and the catalogue are prompt-cached, and everything after the sampler is free
and deterministic. The catalogue is 8.8k characters stuffed today; past ~100 tables it does not
fit, so `catalog_index` retrieves a connected subgraph instead — measured at **77–87% smaller**
on a synthetic 100-table schema. Deploying an update means editing `catalog/catalog.yaml`, not
the code.

**Limitations, in the order I would fix them.**

- **No identity, so no authorisation.** The system is personaless: every question is asked by
  the same anonymous user. There is no RBAC, no ABAC, no row-level security, and no notion
  that a contract might be visible to legal and not to a supplier manager. The compiler takes
  an `rbac_denied_tables` argument and `PolicyDenied` exists as a typed outcome — but nothing
  passes it, so it is a hook, not a feature. For a real deployment this is the blocking gap,
  and it is larger than it looks: table-level denial is the easy half, while document
  retrieval would need per-chunk filtering applied *before* fusion, or a denied passage still
  shapes the ranking of the ones that are allowed.
- **No reranker.** Retrieval is BM25 plus a local LSA dense index fused with RRF. RRF is rank
  *fusion*, not reranking: nothing rescores the fused candidates against the question, so
  precision at the top of the list is whatever the two retrievers agreed on. A cross-encoder
  over the top ~50 is the standard next step and the obvious place to spend latency. I did
  not add one because I had no labelled relevance data to show it helped, and claiming an
  improvement I could not measure would be worse than the gap.
- **The entity graph links companies well and almost nothing else.** ORG links at 312 of
  1,398 mentions; DRUG at 8 of 251, because documents write brand names and the tables hold
  molecules. So a question about a drug across contracts cannot be scoped and falls back to
  corpus-wide retrieval — the exact failure that produces a fluent answer about the wrong
  subject. Fixing it needs a brand-to-molecule mapping the current data does not contain.
- **Structured logs exist; monitoring does not.** Every model call, node execution and
  question emits a JSON line to stderr — node, latency, input and output tokens, cache reads,
  and an outcome code, all correlated by a per-question id that survives the executor's
  threads. That is enough to answer "what did this run do and what did it cost" after the
  fact. It is not monitoring: nothing ships, aggregates, or alerts on these, there are no
  dashboards, no SLOs and no error budget, and a regression in answer quality would be
  noticed by a person or not at all. Cache reads are logged because they are most of the cost
  story — a run where the catalogue prompt misses cache is several times the price of one
  where it hits, and no other signal would show that.
- **The catalogue is unversioned.** It lives in `catalog/catalog.yaml`, which makes it
  editable by a domain expert without touching code — the point — but it carries no version
  and there is no migration path. Renaming a metric silently invalidates every stored plan
  and every eval case that names it, and nothing detects the mismatch. Versioning the file
  and pinning plans to the version they were built against is a small change I would make
  before anyone else edited it.
