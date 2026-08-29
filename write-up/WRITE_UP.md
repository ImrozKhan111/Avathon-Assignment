**Imroz Khan — Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain Risk & Optimization)**

# Supplier risk from FDA records, with the supplier's own disclosures beside it

## 1. Problem & domain

Someone doing supplier due diligence — procurement at a hospital system, or supply-chain risk
at a manufacturer buying from a contract producer — asks two things. *Which of my suppliers
are failing, and how badly?* Then, about the one that worries them: *have they
disclosed anything about it themselves?* The first is answerable from FDA records — 17,897
recalls, 1,624 shortages, 1,440 firms, current to August 2026. The second needs the company's
own words, and 53 of 207 risk-factor passages here carry exactly that: Pfizer's own 10-K
lists "recalls, supply disruptions or shortages" and "the inability to increase production
capacity commensurate with demand" among its manufacturing risks. That is a firm stating its
vulnerability in public, next to the FDA record of it happening.

**I framed this as a cross-source join at first, and the data does not carry that framing.**
`python -m data.audit` reports the shape: of 14 supply agreements, ONE was filed by a firm in
the FDA tables, and only 16 of 1,440 firms are named in an agreement at all. The agreements
are third-party SEC filings from 2001–2006; the shortage feed begins in 2012. So "here is your
contract with this supplier" was never supportable, and I did not check before writing it.

What IS supported: the structured half answers supplier risk on its own, at scale, and the
risk-factor half is sound on both axes the agreements fail — filed BY Pfizer, Teva, Viatris,
Amneal and ICU Medical, all in the FDA tables, 2012–2025, inside the structured window.
"Pfizer has 123 recalls and 83 shortages; here is what Pfizer's own 10-K says about
manufacturing disruption" is one company, one period, its own words. The agreements remain as
industry PRECEDENT, labelled as such, with a warning appended to any answer mixing the
clocks.

**Why agentic, not a single call or a classical model.** A classical model is the wrong shape:
this is retrieval and aggregation over data that already holds the answer, not prediction. A
single long-prompt call fails differently — one question needs a *variable* amount of work and
which work is not knowable in advance. "How many recalls does Pfizer have" is one aggregate;
"which firms have the most shortages, and what do those firms disclose about supply risk" is
an aggregate *whose result determines what to retrieve next*. A system that cannot represent
that dependency must guess the order or run both halves unscoped — which retrieves the wrong
companies' passages and reads perfectly well.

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

**Five agents, split where the INFORMATION changes**, not by task tidiness. The **gate** merges
guardrails, scope and reframing — all three are one judgement about a question in a
conversation. The **linker** is not a model call: staged matching with an explicit
`pending_sme` outcome, separate because a model that resolves entities *and* plans resolves
them differently in each plan. The **planner** turns one question into a typed `{sql | docs}`
DAG knowing the executor boundary and **nothing about columns** — give it the catalogue and it
starts writing plans it cannot validate. The **executors** are the only agents with column
definitions and the corpus; the **synthesizer** writes prose only. Why not fewer: folding the
planner into the SQL agent loses the docs route. Why not more: a separate reframer and scope
check both re-read the same conversation and knew nothing the gate did not.

**Constrained generation, and the model never writes SQL.** Every agent fills a pydantic model
that is also the JSON Schema it is constrained to; metric and column names are `Enum`s built
from the catalogue at import, so a hallucinated metric is not a wrong answer but a token the
sampler cannot emit. The SQL agent fills a typed plan and a deterministic compiler turns it
into parameterised SQL, with six layers between — schema, pydantic, semantic checks,
resolved-entity check, compiler, `EXPLAIN`. This is what the design rests on: the expensive
failure is not a malformed query, it is a well-formed one that quietly counts the wrong rows.

## 3. Results & error analysis

Nine evaluation suites. Deterministic: linker **29/29**, retrieval **18/18**, catalogue
**74/74** plus 7/7 on questions never naming the column they need. Against Haiku 4.5: planner
**60/60**, SQL agent **55/55**, gate **34/39**. 432 unit tests, ~3s, offline.

**Five wrong answers.** Three found by evaluation; two by checking a question that *worked*,
which turned out to be the more productive habit.

- *Fan-out.* Counting firms grouped by a shortages column reported **1,624 firms where there
  are 1,440** — Hospira counted once per shortage. Right order of magnitude, no error,
  invisible in review. Now refused by a cardinality check on the join graph, with the correct
  composed measure named in the refusal.
- *Silent row loss.* An unconditional `INNER JOIN` turned "20 documents" into "6" once a
  breakdown was added, because 14 have no registrant — a breakdown changed the total.
- *Unguessable literals.* `status = 'ongoing'` returned zero rows, which reads exactly like a
  true absence. The prompt now carries complete value lists for low-cardinality columns;
  `availability` holds both `Unavailable` and `Unvailable`, the feed's own typo.
- *"About this firm" is not "by this firm".* Asked what PFIZER discloses, retrieval returned
  passages from Teva's and Viatris's own 10-Ks — both name "Pfizer Injectables" as a
  competitor, so both were eligible under mention-scoping, and the answer attributed Teva's
  words to Pfizer with a citation. The wrong-company failure, through the scope meant to
  prevent it. Authorship now wins where it exists; mentions stay the fallback for a firm that
  filed nothing, which keeps Baxter's 65 contract passages reachable.
- *Entity is not group.* "Recalls for Pfizer" resolved to PFIZER, INC and returned 123 —
  correct, at an exact match — while Hospira, "a Pfizer Company", holds 161 recalls and 195
  shortages of its own. Precise about a legal entity, wrong about a supplier. Which reading is
  right depends on the question, so the answer states which it used.

**Still uncovered: agreement between nodes** — two nodes can each be right about different
companies and synthesis will not notice.

## 4. Production & limitations

**Production — cost.** One question is 1 gate + 1 planner + N executor calls; a real two-node
run measured 7,012 input tokens, **5,007 from cache**. The catalogue is stuffed at 8.8k
characters; past ~100 tables `catalog_index` retrieves a connected subgraph — **77–87%
smaller** on a synthetic 100-table schema. Updating the semantic layer means editing
`catalog/catalog.yaml`, not code.

**Limitations, in the order I would fix them.**

- **The corpus was chosen before the questions were checked.** §1 states the damage;
  `python -m data.audit` reports it as queries, not prose. Two further temporal facts are
  warned about at answer time: both feeds cut mid-2026, so the newest year holds ~8 months
  against full ones, and the snapshot has no as-of dimension — "what did the shortage list
  look like in March" is unanswerable.
- **No identity, so no authorisation.** Personaless — no RBAC, ABAC or RLS. `compiler.compile`
  takes `rbac_denied_tables` and `PolicyDenied` is a typed outcome, but nothing passes it: a
  hook, not a feature. Table denial is the easy half; retrieval needs per-chunk filtering
  *before* fusion, or a passage the user may not see still shapes the ranking of ones they may.
- **Evals are not regression testing, and the instrument is unversioned.** Nothing persists a
  result, nothing measures latency, and the harness never exits non-zero — a collapse would
  print and pass. Worse, the instrument moves: neither the cases nor the check definitions
  carry a version, so "74/74" this week and last may not be the same measurement. Real
  regression testing needs a results database keyed by commit, versioned cases and checks
  stored *with* each result, and budgets that fail the build. No CI runs any of it, and the
  five suites that would catch a *model* regression make live calls.
  Every scoring predicate is deterministic, deliberately: a model judge becomes part of the
  instrument, so its prompt and version would have to be stored with every result.
- **No UAT.** 192 mentions sit at `pending_sme`, **zero** adjudicated — every quality claim
  here is the system marking its own homework.
- **Retrieval stops at fusion; entities stop at companies.** RRF is rank *fusion*, not
  reranking, and a cross-encoder is absent for want of labelled relevance data. ORG links 312
  of 1,398 mentions, DRUG 8 of 251 — documents write brand names, the tables hold molecules.
- **Structured logs, no monitoring.** Latency, tokens, cache reads and outcome per call —
  nothing ships, aggregates or alerts on them.
- **The catalogue is unversioned.** Renaming a metric silently invalidates stored plans.
