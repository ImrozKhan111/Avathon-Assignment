# 5-minute walkthrough — script

**Imroz Khan · Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain)**

Sections match the brief's own structure exactly — 1 min problem and approach, 2 min
decisions and what was ruled out, 1.5 min results and what didn't work, 0.5 min what's next.

Two things in the brief shape this script and are worth re-reading before you record.
**"Do NOT narrate code line by line. Focus on decisions, reasoning, and trade-offs."** And in
the rubric, under Communication: **"Does the walkthrough video communicate insights — not just
demo code?"** So this is not a product demo. The system appears twice, for about forty-five
seconds total, and both times it is *evidence for a decision* rather than a tour.

Written to be SAID, not read. Short sentences, contractions, no dashes to trip over. Read it
aloud twice before you record; anything you stumble on, change to whatever you said instead.

≈ 870 spoken words plus 45 seconds of live screen. That is **5:10 brisk, 5:40 at a normal
pace**, and the brief says five minutes maximum. Two things to drop, in order, if you run
long: the CrewAI and AutoGen sentence in decision one, and the retrieval result at the end of
section 3. Both are in the write-up, and neither is load-bearing for anything else.

**Four windows, no terminal:** the browser at `127.0.0.1:8765`, `write-up/architecture.png`,
`docs/MESSAGE_SCHEMA.pdf`, `write-up/WRITE_UP.pdf`. Nothing here needs a shell.

---

## 0:00–1:00 · Problem and approach choice

**Screen:** start on the UI at `127.0.0.1:8765`, empty, for the first two sentences — the
viewer should see the thing before hearing about it. Then `write-up/architecture.png` and
hold it. Do not walk through the diagram.

> Hi guys, my name is Imroz. This is my assignment video for Track A, agentic AI, and I've
> picked the supply chain scenario.
>
> So who's this for. A supply risk analyst, at a hospital group or a drug distributor, deciding
> whether to keep buying from a supplier. Right now that's three different websites. FDA's
> shortage list, FDA's recall database, and the company's own annual report. Nothing joins them.
>
> They want two things. Which of my suppliers are failing, and how badly. And then, for the one
> that worries them, what has the company said about it itself.
>
> Those live in completely different data. The first one's structured. Seventeen thousand
> recalls, sixteen hundred shortages, fourteen hundred firms, in a database. The second one
> isn't. That's the company writing about itself. Pfizer's 10-K lists recalls and supply
> disruptions as manufacturing risks. And the only thing tying them together is a company name,
> spelled differently in each.
>
> So why agents. There were two obvious alternatives and I want to say why I didn't take
> either.
>
> A machine learning model is the wrong tool, because nobody's predicting anything here. Ask how
> many recalls Endo had last year, and that number is already sitting in the FDA records. You
> just have to go and count it.
>
> And a single big prompt fails on the order. You don't know whose filings to search until the
> query has told you which firms are failing. A system that can't represent that runs both
> halves at once, and tells you something confident about the wrong companies.

## 1:00–3:00 · Key decisions, and what I ruled out

**Screen:** `docs/MESSAGE_SCHEMA.pdf` — page 1, the gate table and the QueryDAG payload
below it. Then the browser for the live beat, then back to the PDF for decision three.

> Four decisions I'd defend.
>
> **One. LangGraph, but I kept the validation out of it.** Most of this pipeline is fixed. Gate,
> linker, planner, synthesizer. What the model writes is the middle. How many SQL nodes and doc
> nodes the question needs, and which wait for which. You don't know that until the planner
> comes back, so I needed something that fires off a wave decided at runtime. That's Send.
>
> What I didn't hand over is the checking. A graph written by a model is untrusted input, so a
> typed schema throws out cycles, dangling edges and unknown executors before anything runs.
>
> CrewAI and AutoGen I ruled out differently. They treat agents as peers having a conversation,
> and free-form agent chat is the exact thing I wanted to make impossible.
>
> **Two. Five agents, split by information, not by tidiness.** A model gets worse long before its
> context window fills up. That's a quality problem, not a truncation problem. So nobody gets
> handed everything. The planner sees which tables exist but not what's in them. The SQL agent
> gets a slice of the catalogue picked for its question. The doc agent only sees passages about
> the firm it was asked about.
>
> **Three, and I'd defend this hardest. Ambiguity is an answer, not an exception.** The failure
> that worries me was never a broken query. It's a perfectly good query that quietly counts the
> wrong rows.

**Live, ~30s.** Type `how many recalls has Endo had since 2024`. The run stops and renders
two buttons — **Endo Pharmaceuticals, Inc.** and **ENDO USA, Inc.** Click the second.

> Two companies. Same group. And depending on which one you meant, the answer's one recall or
> eleven.
>
> Guessing there isn't slightly wrong, it's confidently wrong, and nothing downstream catches
> it, because the query's fine either way. So the linker stops and asks. That's the
> human-in-the-loop checkpoint, and it's here because this is the one failure the system can't
> spot by itself. The click goes back through the guardrail as a fresh turn, so if you type
> "never mind, show me shortages" instead, that works too.

## 3:00–4:30 · Results, and what didn't work

**Screen:** `write-up/WRITE_UP.pdf` page 2, section 3 — the numbers you are reading are on
the page. Then the browser once more for the refusal.

> Nine eval suites. Linker, 29 out of 29. Document retrieval, 18 out of 18. Catalogue
> retrieval, 74 out of 74. And 7 out of 7 on questions that describe a column without naming it.
> 459 unit tests. The ones that make live model calls only run when I run them, and that's
> exactly where a regression would hide.
>
> Two things the evals caught that reading the code didn't.
>
> **Fan-out.** I counted firms grouped by a shortages column and got 1,624. There are 1,440.
> Hospira was getting counted once for every shortage it had. Right ballpark, no error, and
> invisible unless you already know the number. It's refused now.
>
> The second one is what happens when the data's got nothing to give you.

**Live, ~15s.** Type `what did each shortage cost us in lost revenue`. It is refused, naming
the agent that stopped.

> There's no cost column in this schema. And the model never writes SQL. It fills in a typed
> plan, and the first field on that plan is called answerable. Without it, the only way to say
> "I can't do this" is to hand back the nearest query that happens to run. That's where
> confident wrong numbers come from.
>
> One more I didn't expect. Fusing BM25 with the embeddings is worse than BM25 alone. Two out of
> six against three. Put a cross-encoder on top and it goes to four. Fusion buys recall and pays
> in precision, and the reranker is the precision it was missing.

## 4:30–5:00 · What I'd do with more time

**Screen:** `write-up/WRITE_UP.pdf` page 2, section 4 — the limitations, already open from
the previous section. Scroll down rather than switching windows.

> Here's the honest version. Six companies file these disclosures. There are 1,440 firms in the
> tables. So the cross-source half rests on very few companies. There's a command that prints
> that as queries. Run it before you believe any framing of mine, including this one.
>
> Two things I'd do next. The entity graph links companies well and almost nothing else. Drugs
> link at four out of fifty-seven, because filings write brand names and the tables hold
> molecules. Ask about a drug and it falls back to searching everything.
>
> And I'd want the nodes checking they agree. Right now two of them can each be right about a
> different company, and synthesis won't notice.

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
