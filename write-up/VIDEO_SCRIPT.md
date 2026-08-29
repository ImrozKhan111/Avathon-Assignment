# 5-minute walkthrough — script

**Imroz Khan · Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain)**

Structure is the one the brief asks for: 1 min problem/approach, 2 min algorithm decisions
and what was ruled out, 1.5 min results and what didn't work, 0.5 min what's next. The brief
also says **do not narrate code line by line** — so every screen below is either a diagram, a
terminal running, or a file open at one specific thing.

Total spoken words ≈ 700, which lands at 4:45–5:00 at a normal pace. Read it once, then say
it rather than reading it on camera.

---

## 0:00–1:00 · Problem and why agentic

**Screen:** README top table (Track / Scenario / Data), then `results/traces/success.json`
folded to the DAG.

> Supply-chain analysts have two sources that never talk to each other. FDA publishes what
> happened — 1,624 shortages, 17,900 recalls, 1,440 firms. The contracts and 10-K risk
> disclosures say what you can do about it. The join between them is a company name spelled
> five different ways.
>
> The question I built for is "which firms have the most shortages, and what do their
> contracts say about termination." That is not a prediction problem, so classical ML is the
> wrong shape. And it is not one prompt either — because the second half of that question
> cannot be asked until the first half has been answered. You don't know whose contracts to
> search until the query has told you which firms are failing.
>
> That dependency is the reason this is agentic. A system that can't represent it either
> guesses the order, or runs both halves at once — and then it searches the whole corpus and
> answers confidently about the wrong companies.

## 1:00–3:00 · Decisions, and what I ruled out

**Screen:** `docs/MESSAGE_SCHEMA.md`, scrolling between the DAG payload and the SQL plan
payload. Then `triage/serve/semantic.py` at the fan-out check — *point*, don't read.

> Four decisions worth defending.
>
> **One — a custom DAG executor, not LangGraph.** LangGraph was the real alternative and I
> want to be precise about why I passed. LangGraph is excellent when the graph is authored
> once and reused. Mine is *produced by a model on every question* — the nodes, the edges,
> and which executor each node goes to are all model output. What I needed at that boundary
> wasn't durable state, it was a strict schema: reject cycles, reject dangling edges, reject
> unknown executors, then walk it topologically. That's about 150 lines. The trade-off is
> real — I gave up checkpointing and a visual debugger, and I built the trace instead.
> CrewAI and AutoGen I ruled out earlier for a different reason: both model agents as
> conversational peers, and free-form agent chat is exactly the failure mode I wanted to make
> structurally impossible.
>
> **Two — five agents, split where the information changes**, not by task tidiness. The
> planner deliberately does not see column definitions; if it could, it would start writing
> plans it has no way to validate. The SQL agent is the only one that sees the catalogue. I
> tried a separate reframing agent and a separate scope check — both re-read the same
> conversation and neither knew anything the gate didn't, so I merged them back.
>
> **Three — the model never writes SQL.** It fills a typed plan and a deterministic compiler
> turns that into parameterised SQL. Metric and column names are enums built from the
> catalogue, so a hallucinated metric isn't a wrong answer — it's a token the sampler can't
> emit.
>
> **Four — and this is the one I'd defend hardest.** The dangerous failure here was never a
> malformed query. It's a *well-formed* query that quietly counts the wrong rows.

## 3:00–4:30 · Results, and what didn't work

**Screen:** terminal — `python -m eval.run_catalog_index`, then
`results/traces/failure_empty_then_replan.json` showing planner → executor → planner →
executor.

> Nine evaluation suites; the deterministic ones run on every commit. Linker 29 of 29,
> document retrieval 18 of 18, catalogue retrieval 74 of 74. Against Haiku: planner 60 of 60,
> SQL agent 55 of 55, gate 34 of 39. 383 unit tests.
>
> But the interesting part is the three bugs evaluation caught that review didn't.
>
> **Fan-out.** Counting firms grouped by a shortages column returned 1,624 firms — there are
> 1,440. Hospira was being counted once per shortage. Right order of magnitude, no error, and
> completely invisible in review. It's now refused by a cardinality check on the join graph.
>
> **Silent row loss.** An unconditional INNER JOIN turned "20 documents" into "6" the moment
> you added a breakdown, because 14 warning letters have no registrant. Adding a breakdown
> changed the total, which a breakdown must never do.
>
> **Unguessable values.** The model wrote `status = 'ongoing'` and got zero rows — which
> reads exactly like a true absence. The prompt now carries the complete value list for
> low-cardinality columns. My favourite example: the availability column contains both
> "Unavailable" and "Unvailable" — the feed's own typo. No model invents that.
>
> What still doesn't work: this replan loop detects *empty* results, not *wrong* ones. If
> retrieval confidently returns the wrong passages, nothing catches it.

## 4:30–5:00 · With more time

**Screen:** the write-up's limitations section.

> Two things. The entity graph links companies well and almost nothing else — drugs link at 8
> of 251, because documents write brand names and the tables hold molecules. So a question
> about a drug across contracts can't be scoped, and falls back to corpus-wide retrieval —
> the exact failure that produces a fluent answer about the wrong subject.
>
> And I'd want an agreement check between nodes. Right now two nodes can each be correct
> about different companies and the synthesis won't notice.

---

## Recording notes

- **Do not** open `triage/` and scroll. Every file above is opened at one thing and pointed at.
- Have the terminal pre-warmed: the build is done, the DB exists, and the eval command has
  been run once so it's fast on camera.
- The three bugs in section 3 are the strongest 45 seconds in the video — the brief says
  reasoning outweighs accuracy, and those are the moments that show it. Do not rush them.
- If you overrun, cut decision **three** (the model never writes SQL). It is visible in the
  schema doc and the write-up; the others are not.
- Upload unlisted to YouTube or Drive, then replace *(link to be added)* in the README table.
