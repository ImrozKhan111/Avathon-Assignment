# 5-minute walkthrough — script

**Imroz Khan · Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain)**

Structure is the one the brief asks for: 1 min problem/approach, 2 min algorithm decisions
and what was ruled out, 1.5 min results and what didn't work, 0.5 min what's next. The brief
also says **do not narrate code line by line** — so every screen below is either a diagram, a
terminal running, or a file open at one specific thing.

Total spoken words ≈ 920. That is 5:30 at a normal pace, so it needs a brisk one — or cut
decision three, as the notes at the bottom say. Read it once, then say it rather than reading
it on camera.

---

## 0:00–1:00 · Problem and why agentic

**Screen:** `write-up/architecture.svg` — hold on the three columns for a beat before you
start, then let it sit while you talk. Do not walk through it box by box.

> Supplier due diligence asks two things. Which suppliers are failing and how badly — and
> then, about the one that worries you, has the company said anything about it itself.
>
> The first half is FDA records: 17,897 recalls back to 2006, 1,624 shortages back to 2012,
> 1,440 firms, pulled in August 2026. The second is the company's own words — six 10-K
> risk-factor sections, where Pfizer lists "recalls, supply disruptions or shortages" among
> its manufacturing risks. The join between them is a company name spelled five ways.
>
> That is not a prediction problem, so classical ML is the wrong shape. And it is not one
> prompt either, on two counts. Context — 69 column definitions and 207 passages do not fit,
> and stuffing them degrades the answer before it truncates. And order — you don't know whose
> disclosures to search until the query has told you which firms are failing. A system that
> can't represent that dependency either guesses the order, or runs both halves at once and
> answers confidently about the wrong companies.
>
> One thing up front, because it is the honest frame for everything after it. I checked
> whether the two halves actually meet, and they meet narrowly: six companies disclose
> against 1,440 in the tables. `python -m data.audit` prints that as queries rather than
> claims, and I would rather you ran it than took my word.

## 1:00–3:00 · Decisions, and what I ruled out

**Screen:** `docs/MESSAGE_SCHEMA.md`, scrolling between the DAG payload and the SQL plan
payload. Then `triage/serve/semantic.py` at the fan-out check — *point*, don't read.

> Four decisions worth defending.
>
> **One — LangGraph, and I changed my mind about it.** I first wrote a custom DAG executor,
> because the graph here is *produced by a model on every question* and I assumed a library
> built around static graphs wouldn't take that. I tested the assumption instead of trusting
> it, and it was wrong twice: `Send` fans out to arbitrary depth, and `interrupt()` with a
> SQLite checkpointer gives durable human-in-the-loop I could not have built credibly in a
> weekend. So orchestration is LangGraph and validation stayed mine — the typed schema still
> rejects cycles, dangling edges and unknown executors before anything runs. CrewAI and AutoGen I ruled out for a different reason: both model
> agents as conversational peers, and free-form agent chat is the failure mode I wanted to
> make structurally impossible.
>
> **Two — five agents, split where the information changes**, not by task tidiness. The
> planner never sees column definitions; if it could, it would start writing plans it has no
> way to validate. I tried a separate reframing agent and a separate scope check — both
> re-read the same conversation and knew nothing the gate didn't, so I merged them back.
>
> **Three — the model never writes SQL.** It fills a typed plan and a deterministic compiler
> turns that into parameterised SQL. Metric and column names are enums built from the
> catalogue, so a hallucinated metric isn't a wrong answer — it's a token the sampler can't
> emit.
>
> **Four — the one I'd defend hardest.** The dangerous failure here was never a malformed
> query. It's a *well-formed* query that quietly counts the wrong rows.

## 3:00–4:30 · Results, and what didn't work

**Screen:** terminal — `python -m eval.run_catalog_index`, then a trace in `results/traces/`
folded to the DAG. **Re-record the traces before filming** — the committed ones ask about
supply agreements, which are no longer in the corpus.

> Nine evaluation suites; the deterministic ones run on every commit. Linker 29 of 29,
> document retrieval 18 of 18, catalogue retrieval 74 of 74, and 7 of 7 on questions that
> describe a column rather than name it. 433 unit tests. The suites that make live model calls
> run only when I run them — which is exactly where a model regression would hide, and the
> write-up says so.
>
> One number I will not dress up. On six questions worded without the vocabulary of the
> passage that answers them, BM25 and the embedder tie at three of six, and fusing them
> scores two. Two hundred passages of one genre is too small to separate two retrievers. I
> kept both because the cost is a matrix multiply — but the eval says that, not me.
>
> But the interesting part is the three bugs evaluation caught that review didn't.
>
> **Fan-out.** Counting firms grouped by a shortages column returned 1,624 — there are 1,440.
> Hospira was counted once per shortage. Right order of magnitude, no error, invisible in
> review. Now refused by a cardinality check on the join graph.
>
> **Silent row loss.** An unconditional INNER JOIN dropped every document with no registrant
> the moment you added a breakdown. Adding a breakdown changed the total, which a breakdown
> must never do.
>
> **Unguessable values.** The model wrote `status = 'ongoing'` and got zero rows — which
> reads exactly like a true absence. The prompt now carries the complete value list for
> low-cardinality columns. Availability holds both "Unavailable" and "Unvailable", the feed's
> own typo. No model invents that.
>
> What still doesn't work: this replan loop detects *empty* results, not *wrong* ones. If
> retrieval confidently returns the wrong passages, nothing catches it.

## 4:30–5:00 · With more time

**Screen:** the write-up's limitations section.

> Two things. The entity graph links companies reasonably and almost nothing else — drugs
> link at four of fifty-seven, because filings write brand names and the tables hold
> molecules. So a question about a drug cannot be scoped, and falls back to corpus-wide
> retrieval — the exact failure that answers fluently about the wrong subject.
>
> And an agreement check between nodes: right now two nodes can each be correct about
> different companies and synthesis won't notice.

---

## Recording notes

- **Do not** open `triage/` and scroll. Every file above is opened at one thing and pointed at.
- **If asked about the checkpointer, be precise.** `conversation.py` implements the
  interrupt/resume graph and its tests exercise it, but `cli.py` and `ui.py` do not construct
  it — they park a pending clarification in `sessions.db` and re-enter on the next turn. The
  diagram draws it dashed for that reason. Claiming durable mid-graph resume end to end is
  the one thing in this deck that would not survive a follow-up question.
- Have the terminal pre-warmed: the build is done, the DB exists, and the eval command has
  been run once so it's fast on camera.
- The three bugs in section 3 are the strongest 45 seconds in the video — the brief says
  reasoning outweighs accuracy, and those are the moments that show it. Do not rush them.
- If you overrun, cut decision **three** (the model never writes SQL). It is visible in the
  schema doc and the write-up; the others are not.
- Upload unlisted to YouTube or Drive, then replace *(link to be added)* in the README table.
