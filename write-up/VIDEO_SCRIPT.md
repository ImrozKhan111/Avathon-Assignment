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

≈ 895 spoken words plus 45 seconds of live screen. **5:50 brisk, 6:30 at a normal pace.**

Be honest with yourself about that: the brief says five minutes maximum, and this is over.
Every remaining paragraph answers something the rubric asks for, so the last minute has to
come out of delivery or out of a whole beat, not out of trimming words. In order:

1. **Speak at pace.** Read it aloud timed. Most people land near 175 words a minute on
   material they wrote and rehearsed, which is 5:50.
2. **Cut decision one's second paragraph** — validation and the CrewAI comparison, about 20
   seconds. The framework choice survives on `Send` alone.
3. **Cut the abstention beat** in section 3, about 30 seconds including the live moment. It is
   the best thing in the video after Abbott, so cut it last.

Sections run 1:30 / 2:35 / 1:30 / 0:40 against the brief's 1 / 2 / 1.5 / 0.5. Section 2 is
where the overrun is.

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
> So, picture a supply risk analyst. Works at a hospital group, or a drug distributor. Their job
> is deciding whether to keep buying from a supplier. To answer that they need three separate
> data sources. FDA shortage records, FDA recall records, and the company's own filings. Three
> different formats, and nothing joins them.
>
> What I've built for them is a chatbot. That's it on screen. They type a question about a
> supplier in plain English, and it finds the answer across all three.
>
> A lot of what they ask is simple enough. How many recalls has this supplier had since 2024.
> Which of my drugs are in shortage right now. The hard ones need two of those sources at the
> same time. Say, which of my suppliers are failing and how badly — that's the FDA records. And
> then, for the one that worries me, what has that company said about it itself. That part is
> only in their own filings.
>
> And those two are completely different kinds of data. The FDA side is structured tables. The
> filings are unstructured prose. And the only join between them is a company name, spelled
> differently in each.
>
> So why did I build this as an agent system. Because a question like that one has to be split
> into pieces, the pieces have to run in a particular order, and each piece needs a different
> slice of information to do its job. That's what agents give you.
>
> I did consider two other approaches, and I want to say why I ruled them out.
>
> A machine learning model is the wrong tool, because nobody's predicting anything here. The
> answers are already in the records. You just have to go and find them.
>
> And a single big prompt doesn't scale. This is six tables and two hundred passages today.
> Point it at a real company and it's hundreds of tables and millions of documents. It won't
> fit, and the part that does fit makes the answer worse. I'll come back to that.

## 1:00–3:00 · Key decisions, and what I ruled out

**Screen:** `docs/MESSAGE_SCHEMA.pdf` — page 1, the gate table and the QueryDAG payload
below it. Then the browser for the live beat, then back to the PDF for decision three.

> Three design decisions I'd defend. How the agents are orchestrated, where I drew the lines
> between them, and what the system does when it isn't sure.
>
> **One. LangGraph, but I kept the validation out of it.** Most of the pipeline is fixed. Gate,
> linker, planner, synthesizer. What the model writes is the middle: how many SQL nodes and doc
> nodes a question needs, and which wait for which. You don't know that until the planner comes
> back, so I needed something that fires off a wave decided at runtime.
>
> What I didn't hand over is the checking. A graph written by a model is untrusted input, so a
> typed schema throws out cycles and dangling edges before anything runs.
>
> CrewAI and AutoGen I ruled out for a different reason. In both of those, agents talk to each
> other in plain English. One writes a paragraph, the next one reads it and writes another. And
> nothing in the middle gets checked, because you can't validate a paragraph. Here every message
> between agents is a typed object with a schema, like the ones on screen. A bad one gets
> rejected instead of interpreted.
>
> **Two. Progressive disclosure.** The one I said I'd come back to, and it's what decides where
> the agents split. Every agent only sees what it needs for the decision it's making.
>
> Take "which of my suppliers are failing, and what have they said about it". The planner only
> needs to know that's two jobs and one depends on the other, so it never sees a single column.
> The SQL agent does see columns, but only the slice its question could touch. And the document
> agent doesn't know which companies to search for until the SQL side comes back and tells it.
> One prompt searches everything, and gives you a confident answer about the wrong companies.
>
> **Three, and I'd defend this hardest. Ambiguity has to be an answer.** The failure that
> worries me was never a broken query. It's a good query that quietly counts the wrong rows.

**Live, ~30s.** Type `how many recalls has Endo had since 2024`. The run stops and renders
two buttons — **Endo Pharmaceuticals, Inc.** and **ENDO USA, Inc.** Click the second.

> Two companies, same group, and depending on which one you meant the answer's one recall or
> eleven. Guessing there isn't slightly wrong, it's confidently wrong, and nothing downstream
> catches it because the query's fine either way.
>
> So the linker stops and asks. That's the human-in-the-loop checkpoint, and it's here because
> this is the one failure the system can't spot by itself. The click goes back through the
> guardrail as a fresh turn, so "never mind, show me shortages" works too.

## 3:00–4:30 · Results, and what didn't work

**Screen:** `write-up/WRITE_UP.pdf` page 2, section 3 — the numbers you are reading are on
the page. Then the browser once more for the refusal.

> Nine eval suites. Linker 29 out of 29, document retrieval 18 out of 18, catalogue retrieval
> 74 out of 74, and 7 out of 7 on questions that describe a column without naming it. 459 unit
> tests. The ones that make live model calls only run when I run them, and that's exactly where
> a regression would hide. And these are small evals — they tell you the direction, not the
> size.
>
> Two things the evals caught that reading the code didn't.
>
> **Fan-out.** I counted firms grouped by a shortages column and got 1,624. There are 1,440.
> Hospira was counted once for every shortage it had. Right ballpark, no error, and invisible
> unless you already know the number. It's refused now.
>
> The second is what happens when the data's got nothing to give you.

**Live, ~15s.** Type `what did each shortage cost us in lost revenue`. It is refused, naming
the agent that stopped.

> There's no cost column in this schema. And the model never writes SQL. It fills in a typed
> plan, and the first field on that plan is called answerable. Without it, the only way to say
> "I can't do this" is to hand back the nearest query that happens to run. That's where
> confident wrong numbers come from.

## 4:30–5:00 · What I'd do with more time

**Screen:** `write-up/WRITE_UP.pdf` page 2, section 4 — the limitations, already open from
the previous section. Scroll down rather than switching windows.

> Here's the honest limitation. Six companies file these disclosures, against 1,440 firms in the
> tables. So the cross-source half rests on very few companies. There's a command that prints
> that as queries — run it before you believe any framing of mine, including this one.
>
> Two things I'd do next. The entity graph links companies well and almost nothing else. Drugs
> link at four out of fifty-seven, because filings write brand names and the tables hold
> molecules. And I'd want the nodes checking they agree, because right now two of them can each
> be right about a different company and synthesis won't notice.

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
- **If you come in under time**, add back the retrieval result, which is the strongest number
  in the project: fusing BM25 with the embeddings is WORSE than BM25 alone, two of six against
  three; a cross-encoder over the fused pool takes it to four. Fusion buys recall and pays in
  precision, and the reranker is the precision it was missing. It was cut for time, not because
  it is weak. The other add-back is unguessable literals: the model
  wrote `status = 'ongoing'`, got zero rows, and that reads exactly like a true absence. The
  prompt now carries complete value lists, and `availability` holds both "Unavailable" and
  "Unvailable" — the feed's own typo, which no model would invent. It was cut for length, not
  for weakness.
- If you overrun, cut decision **three**. It is visible in the schema doc and the write-up.
- Upload unlisted to YouTube or Drive, then replace *(link to be added)* in the README table.
