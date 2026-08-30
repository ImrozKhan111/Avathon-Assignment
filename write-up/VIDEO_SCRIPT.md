# 5-minute walkthrough — script

**Imroz Khan · Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain)**

Sections match the brief's own structure exactly — 1 min problem and approach, 2 min
decisions and what was ruled out, 1.5 min results and what didn't work, 0.5 min what's next.

Two things in the brief shape this script and are worth re-reading before you record.
**"Do NOT narrate code line by line. Focus on decisions, reasoning, and trade-offs."** And in
the rubric, under Communication: **"Does the walkthrough video communicate insights — not just
demo code?"** So this is not a product demo. The system appears twice, for about forty-five
seconds total, and both times it is *evidence for a decision* rather than a tour.

≈ 815 spoken words plus 45 seconds of live screen — **5:30 brisk, 6:00 at a normal pace.**
The brief says five minutes maximum, so this WILL need a cut, not might. Take it from
decision **one**: the CrewAI and AutoGen sentence is in the write-up and the LangGraph half
stands without it. If that is not enough, decision **three** goes next — the abstention beat
in section 3 demonstrates the same point without the setup.

**Four windows, no terminal:** the browser at `127.0.0.1:8765`, `write-up/architecture.png`,
`docs/MESSAGE_SCHEMA.pdf`, `write-up/WRITE_UP.pdf`. Nothing here needs a shell.

---

## 0:00–1:00 · Problem and approach choice

**Screen:** start on the UI at `127.0.0.1:8765`, empty, for the first two sentences — the
viewer should see the thing before hearing about it. Then `write-up/architecture.png` and
hold it. Do not walk through the diagram.

> I'm Imroz Khan. This is Track A, agentic AI, on the supply-chain scenario.
>
> The person this is for is a supply-risk analyst at a hospital group or a drug distributor,
> deciding whether to keep buying from a manufacturer. Today that means three separate sites —
> FDA's shortage list, FDA's recall database, and the company's own annual report — and
> nothing joins them. They ask two things: which suppliers are failing and how badly, and then,
> about the one that worries them, what the company has said about it itself.
>
> Those are different kinds of data. The first is **structured** — 17,897 recalls, 1,624
> shortages, 1,440 firms in a database. The second is **unstructured** — the company's own
> prose, where Pfizer's 10-K lists "recalls, supply disruptions or shortages" among its
> manufacturing risks. The only join between them is a company name, written differently in
> each.
>
> Not a prediction problem — the answer is already in the data, so classical ML is the wrong
> shape. Not one prompt either: you don't know whose disclosures to search until the query has
> told you which firms are failing, and a system that can't represent that dependency answers
> confidently about the wrong companies.

## 1:00–3:00 · Key decisions, and what I ruled out

**Screen:** `docs/MESSAGE_SCHEMA.pdf` — page 1, the gate table and the QueryDAG payload
below it. Then the browser for the live beat, then back to the PDF for decision three.

> **One — LangGraph, with validation kept outside it.** Most of the pipeline is fixed: gate,
> linker, planner, synthesizer. What the model authors is the middle — how many SQL and
> document nodes a question needs, and which wait on which. That shape isn't known until the
> planner returns, so I needed an orchestrator that dispatches a wave decided at runtime, which
> is what `Send` does. Validation I kept: a model-authored subgraph is untrusted input, so a
> typed schema rejects cycles, dangling edges and unknown executors before anything runs.
> CrewAI and AutoGen I ruled out differently — both model agents as conversational peers, and
> free-form agent chat is the failure mode I wanted to make impossible by construction.
>
> **Two — progressive disclosure, which is what sets the agent boundaries.** A model's
> judgement degrades long before its context window fills; the failure is quality, not
> truncation. So nothing here is handed everything: the planner sees which tables exist but not
> their columns, the SQL agent a catalogue slice chosen for its question, the document agent
> only passages scoped to the firm it was asked about. Boundaries fall where the information
> changes, not where the tasks look tidy.
>
> **Three, and the one I'd defend hardest — ambiguity is an outcome, not an exception.** The
> dangerous failure was never a malformed query. It is a well-formed query that quietly counts
> the wrong rows.

**Live, ~30s.** Type `how many recalls has Endo had since 2024`. The run stops and renders
two buttons — **Endo Pharmaceuticals, Inc.** and **ENDO USA, Inc.** Click the second.

> Two entities of the same group, and the answer is one recall or eleven depending on which
> you meant. Guessing is not slightly wrong, it is confidently wrong, and nothing
> downstream catches it — the query is well-formed either way. So the linker stops and asks.
> That is the human-in-the-loop checkpoint, and it sits here because this is the one failure
> the system cannot detect alone. The click re-enters through the gate, so "never mind, show
> me shortages" is handled rather than taken as a choice of firm.

## 3:00–4:30 · Results, and what didn't work

**Screen:** `write-up/WRITE_UP.pdf` page 2, section 3 — the numbers you are reading are on
the page. Then the browser once more for the refusal.

> Linker 29 of 29, document retrieval 18 of 18, catalogue retrieval 74 of 74, and 7 of 7 on
> questions that describe a column rather than name it. 459 unit tests. The suites making live
> model calls run only when I run them — which is where a regression would hide.
>
> **Fan-out.** Counting firms grouped by a shortages column returned 1,624 — there are 1,440.
> Hospira was counted once per shortage. Right order of magnitude, no error raised, invisible
> in review. Now refused by a cardinality check on the joins.
>
> Then there is what happens when the data has nothing to give.

**Live, ~15s.** Type `what did each shortage cost us in lost revenue`. It is refused, naming
the agent that stopped.

> There is no cost column here. The model never writes SQL — it fills a typed plan whose first
> field is `answerable`. Without that field the only way to express a capability gap is the
> nearest plan that compiles: a confident number for a question the data cannot answer.
>
> And one result I did not expect. Fusing BM25 with the embedder is WORSE than BM25 alone —
> two of six against three. A cross-encoder over the fused pool takes it to four. Fusion buys
> recall and pays in precision; the reranker was the precision it was missing. Neither half is
> worth having on its own.

## 4:30–5:00 · What I'd do with more time

**Screen:** `write-up/WRITE_UP.pdf` page 2, section 4 — the limitations, already open from
the previous section. Scroll down rather than switching windows.

> The honest frame, and it is in the write-up rather than buried: six companies disclose
> against 1,440 in the tables, so the cross-source half rests on very few. `data.audit` prints
> that as queries — run it before believing any framing of mine, including this one.
>
> Two things next. The entity graph links companies and almost nothing else — drugs at four of
> fifty-seven, because filings write brands and the tables hold molecules, so a drug question
> falls back to searching everything. And an agreement check between nodes: two can each be
> right about different companies and synthesis won't notice.

---

## Recording notes

- **The two live moments are evidence, not a demo.** If either starts running long, cut it and
  say the line instead. The rubric asks whether the video communicates insights, not whether
  it shows the tool working.
- **The Endo beat is deterministic end to end** — the linker asks with no model involved, and
  a reply naming one option resolves without one either. Verify the two counts on the day; the
  whole point is that they differ.
- **The question needs its date range.** "How many recalls has Endo had" with no window is not
  a question an analyst asks. Abbott, the earlier candidate, has recalls only in 2012 and 2016,
  so any realistic window returns zero from both options — which is why the subject changed.
- **Restart `ui.py` after any code change.** Python loads modules at import, so a server left
  running from yesterday is still executing yesterday's `cli.py`. This cost a debugging session
  already.
- **The abstention beat is NOT deterministic.** It is the SQL agent choosing `answerable:
  false` after reading the catalogue, so it is a model decision. Rehearse it, and have a spare
  ready (`which firms have the highest recall rate per employee` — no employee data either).
  If it answers instead of refusing, cut the beat rather than arguing with it on camera.
- **Do not claim the SQL agent asks the user anything.** It abstains with a reason; it does not
  raise an interactive clarification. `ClarificationNeeded` is raised in exactly one place, the
  linker. Entity ambiguity gets buttons, capability gaps get a refusal.
- **A question takes 10–30 seconds** — three to five sequential model calls. Speak the written
  line over each wait, or cut it in the edit. Do not sit watching a spinner.
- **Four windows, no terminal.** The browser at `127.0.0.1:8765`, `architecture.png`,
  `MESSAGE_SCHEMA.pdf`, `WRITE_UP.pdf`. Open all four before recording and move between them
  with Cmd-Tab; nothing in this script needs a shell.
- **Pre-warm everything.** Build done, DB present, `ui.py` already running, one throwaway
  question asked so nothing is cold, then `new conversation` for a clean history.
- **If asked about the checkpointer, be precise.** `conversation.py` implements the
  interrupt/resume graph and its tests exercise it, but `cli.py` and `ui.py` park a pending
  clarification in `sessions.db` and re-enter on the next turn. The diagram draws it dashed for
  that reason.
- **Re-record `results/traces/` before filming.** The committed traces ask about supply
  agreements, which are no longer in the corpus.
- **"Personaless" is about authorisation, not about the user.** If challenged: the video names
  the intended user, and the write-up says there is no RBAC, ABAC or row-level security. Those
  are different claims — one is who it is for, the other is that the system does not
  authenticate or restrict anyone. Do not let them be read as a contradiction.
- **Do not** open `triage/` and scroll. Every file above is opened at one thing and pointed at.
- **If you come in under time**, the bug worth adding back is unguessable literals: the model
  wrote `status = 'ongoing'`, got zero rows, and that reads exactly like a true absence. The
  prompt now carries complete value lists, and `availability` holds both "Unavailable" and
  "Unvailable" — the feed's own typo, which no model would invent. It was cut for length, not
  for weakness.
- If you overrun, cut decision **three**. It is visible in the schema doc and the write-up.
- Upload unlisted to YouTube or Drive, then replace *(link to be added)* in the README table.
