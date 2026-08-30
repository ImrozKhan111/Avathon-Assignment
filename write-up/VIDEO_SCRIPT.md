# 5-minute walkthrough — script

**Imroz Khan · Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain)**

The brief asks for problem and approach, algorithm decisions and what was ruled out, results
and what didn't work, and what's next. It also says **do not narrate code line by line** — so
the middle of this video is the system running, not files being scrolled.

Total spoken words ≈ 930 — about 5:40 read briskly, so the notes at the foot say what to cut
first. The demo section is deliberately word-light: what carries it is what happens on
screen, and talking over it is how a demo stops being one.

---

## 0:00–0:40 · The problem

**Screen:** `write-up/architecture.svg`. Hold it while you talk. Do not walk through it.

> Supplier due diligence asks two things. Which suppliers are failing and how badly — and
> then, about the one that worries you, has the company said anything about it itself.
>
> The first half is FDA records: 17,897 recalls, 1,624 shortages, 1,440 firms. The second is
> the company's own words — 10-K risk-factor sections, where Pfizer lists "recalls, supply
> disruptions or shortages" among its manufacturing risks. The join between them is a company
> name spelled five different ways.
>
> Not a prediction problem, so classical ML is the wrong shape. Not one prompt either: you
> don't know whose disclosures to search until the query has told you which firms are failing,
> and a system that can't represent that dependency runs both halves at once and answers
> confidently about the wrong companies.

## 0:40–2:10 · The system, running

**Screen:** `python ui.py`, browser at `127.0.0.1:8000`. Nothing else. Let the screen do it.

**Beat 1 — ask an ambiguous question.** Type `how many recalls does Abbott have`.

> Watch what it does rather than what it says.

The run stops and the UI renders two buttons: *"Abbott" matches more than one firm equally
well. Which did you mean?* — **Abbott Laboratories** and **Abbott's Compounding Pharmacy**.

> Those two firms have five recalls and forty-three. A system that guesses here is not
> slightly wrong, it is confidently wrong, and nothing downstream catches it — the query is
> well-formed either way. So the linker refuses to pick. Ambiguity is an outcome, not an
> exception.

**Beat 2 — answer it.** Click **Abbott's Compounding Pharmacy**.

> The click goes back in as the next turn, through the same guardrail as any question — so
> "never mind, show me shortages instead" is handled too, rather than read as a choice of
> firm.

The answer arrives with the count and a **Sources** line.

**Beat 3 — ask something the data cannot answer.** Type `what did each shortage cost us in
lost revenue`.

It comes back refused, naming the agent that stopped and why.

> There is no cost column in this schema, and this is the other half of the same idea. The
> first field of the typed plan is `answerable` — so after seeing the column definitions the
> agent can say "there is no measure for that", instead of returning the nearest plan that
> compiles. That is where confident wrong numbers come from.

**Beat 4 — a cross-source question.** Type `how many recalls does Pfizer have and what does
its 10-K say about manufacturing risk`. Then click *how this was answered*.

> Two nodes and an edge between them. The SQL node resolves Pfizer, the document node
> retrieves scoped to that firm rather than to whatever ranked well — and every answer carries
> the graph that produced it. A wrong answer is only diagnosable if you can see this.

## 2:00–3:30 · Decisions, and what I ruled out

**Screen:** `docs/MESSAGE_SCHEMA.md` at the SQL plan payload, then `triage/serve/semantic.py`
at the fan-out check — *point*, don't read.

> Four decisions worth defending.
>
> **One — LangGraph, and I changed my mind about it.** I first wrote a custom DAG executor,
> because the graph here is produced by a model on every question and I assumed a library
> built around static graphs wouldn't take that. I tested the assumption rather than trusting
> it, and it was wrong: `Send` fans out to arbitrary depth. So orchestration is LangGraph and
> validation stayed mine. CrewAI and AutoGen I ruled out differently: both model agents as
> conversational peers, and free-form agent chat is the failure mode I wanted to make
> structurally impossible.
>
> **Two — five agents, split where the information changes**, not by task tidiness. The
> planner never sees column definitions; if it could it would start writing plans it has no
> way to validate. I tried a separate reframing agent and a separate scope check — both
> re-read the same conversation and knew nothing the gate didn't, so I merged them back.
>
> **Three — the model never writes SQL.** It fills the typed plan you just saw abstain, and a
> compiler turns that into parameterised SQL. Metric and column names are enums built from the
> catalogue, so a hallucinated metric is a token the sampler cannot emit.
>
> **Four — the one I'd defend hardest.** The dangerous failure here was never a malformed
> query. It is a *well-formed* query that quietly counts the wrong rows.

## 3:30–4:30 · Results, and what didn't work

**Screen:** terminal — `python -m eval.run_catalog_index`, then `python -m data.audit`.

> Linker 29 of 29, document retrieval 18 of 18, catalogue retrieval 74 of 74, and 7 of 7 on
> questions that describe a column rather than name it. 433 unit tests. The suites that make
> live model calls run only when I run them — which is where a model regression would hide.
>
> Two bugs the evals caught and review didn't.
>
> **Fan-out.** Counting firms grouped by a shortages column returned 1,624 — there are 1,440.
> Hospira was counted once per shortage. Right order of magnitude, no error, invisible in
> review. Now refused by a cardinality check on the join graph.
>
> **Unguessable values.** The model wrote `status = 'ongoing'` and got zero rows — which reads
> exactly like a true absence. The prompt now carries complete value lists for low-cardinality
> columns. Availability holds both "Unavailable" and "Unvailable", the feed's own typo. No
> model invents that.
>
> And one result I will not dress up. On six questions worded without the vocabulary of the
> passage that answers them, BM25 and the embedder tie, and fusing them is slightly worse. Two
> hundred passages of one genre is too small to separate two retrievers. I kept both because
> the cost is a matrix multiply — but the eval says that, not me.

## 4:30–5:00 · What I'd do next

**Screen:** `python -m data.audit` output, section 3 and the verdict.

> The honest frame: six companies disclose against 1,440 in the tables, so the cross-source
> half rests on very few firms. That command prints it as queries rather than claims, and I
> would rather you ran it than took my word.
>
> Two things next. The entity graph links companies reasonably and almost nothing else — drugs
> link at four of fifty-seven, because filings write brand names and the tables hold molecules.
> A drug question falls back to corpus-wide retrieval: the exact failure that answers fluently
> about the wrong subject.
>
> And an agreement check between nodes: two nodes can each be correct about different
> companies and synthesis won't notice.

---

## Recording notes

- **Rehearse the demo until it is boring.** It is the only part that cannot be re-cut, and it
  is now the centre of the video.
- **A question takes 10–30 seconds** — three to five sequential model calls. That is dead air
  on camera. Either speak the line written over each beat while it runs, or cut the wait in
  the edit. Do not sit in silence watching a spinner.
- **Pre-warm everything.** Build done, DB present, `ui.py` already running, one throwaway
  question already asked so nothing is cold. Use a fresh session for the take (`new
  conversation`) so history starts clean.
- **Abbott is the demo, and it is deterministic** — the linker asks with no model involved, so
  this beat cannot fail on you. Verify the two recall counts on the day; the point of the beat
  is that they differ.
- **Beat 3 is NOT deterministic.** Abstention is the SQL agent choosing `answerable: false`
  after reading the catalogue, so it is a model decision and could come out differently.
  Rehearse it, and have a second question ready ("which firms have the highest recall rate per
  employee" — no employee data either). If it answers instead of refusing, cut the beat rather
  than arguing with it on camera.
- **Do not claim the SQL agent asks the user anything.** It abstains with a reason; it does not
  raise an interactive clarification. `ClarificationNeeded` is raised in exactly one place —
  the linker. Entity ambiguity gets buttons, capability gaps get a refusal, and conflating the
  two on camera is a claim the code does not support.
- **Re-record `results/traces/` before filming.** The committed traces ask about supply
  agreements, which are no longer in the corpus.
- **If asked about the checkpointer, be precise.** `conversation.py` implements the
  interrupt/resume graph and its tests exercise it, but `cli.py` and `ui.py` do not construct
  it — they park a pending clarification in `sessions.db` and re-enter on the next turn. The
  diagram draws it dashed for that reason. Claiming durable mid-graph resume end to end is the
  one thing here that would not survive a follow-up question.
- **Do not** open `triage/` and scroll. Every file above is opened at one thing and pointed at.
- If you overrun, cut decision **three** (the model never writes SQL). It is visible in the
  schema doc and the write-up; the others are not.
- Upload unlisted to YouTube or Drive, then replace *(link to be added)* in the README table.
