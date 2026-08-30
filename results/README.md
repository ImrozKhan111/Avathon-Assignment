# Agent interaction traces

Four end-to-end runs, captured with `cli.answer(...)` and committed verbatim. Each is the
complete forensic record: what every agent was asked, what it returned, which node ran in
which wave, and why anything failed or stopped.

Reproduce any of them with:

    python cli.py "<the question>" --json

---

## success_dependent.json — two executors, and an edge that carries data

> *which firms have the most recalls since 2024 and what do their risk factor filings say
> about manufacturing quality*

    gate -> linker -> planner -> executor (2 waves) -> synthesizer

The planner returns two nodes and one edge:

    top_recall_firms      sql    depends_on []
    quality_risk_factors  docs   depends_on [top_recall_firms]

"their filings" is not answerable until the first node has said whose. The executor runs them
in two waves and hands the firms found by the first down the edge as scope for the second —
which is the whole reason an edge carries data and not just order. Run the document search
unscoped and it retrieves manufacturing-quality passages from the whole corpus and answers
fluently about companies nobody asked about.

Worth reading: the planner stage for `depends_on`, and the executor's `waves`, which show the
serialisation was necessary rather than incidental.

## hitl_clarification.json — the system stops, a person decides, the run resumes

> turn 1 — *how many recalls has Endo had since 2024*
> turn 2 — *ENDO USA, Inc.*

Two turns in one session. The first ends in `E_CLARIFY` rather than an answer: "Endo" matches
`Endo Pharmaceuticals, Inc.` and `ENDO USA, Inc.` equally well, and they are different
companies with different recall counts. Nothing downstream could tell a wrong pick from a
right one, because the query is well formed either way — so the linker refuses to guess and
returns the options instead.

The second turn resumes. Read `stage[1]` of `turn_2`:

    "resumed": true
    "how": ["user:clarification~chosen from the offered options"]

The provenance records that a person made this call, not the matcher. The reply is also
re-checked before it is applied — it passes the gate like any other turn, so abandoning the
question ("never mind, show me shortages") stays possible, and a reply naming a firm that was
never offered is rejected rather than read as the first option.

## failure_capability_gap.json — the SQL agent declines, then the plan is reconsidered

> *what did each shortage cost us in lost revenue*

    gate -> linker -> planner -> executor -> planner -> executor -> synthesizer

The first plan sends one `sql` node, and the SQL agent declines it outright:

    E_NO_CAPABILITY: This data records that a shortage happened but not what it cost —
    there is no financial or revenue information in it.

That refusal is structural rather than a guess: `answerable: false` is a field in the agent's
output schema, so declining is something it can express instead of approximating with the
nearest plan that compiles. A record count returned here would be a number nothing downstream
could tell was wrong.

The second planner entry is the replan — the failure is fed back and the question is tried
against the documents instead, which is the right thing to attempt. The passages do not carry
revenue either, and the answer says so rather than implying the results cover it.

## failure_empty_then_replan.json — every node runs, nothing is found, nothing is invented

> *what do Zydus Pharmaceuticals' risk factor filings say about sterility failures*

    gate -> linker -> planner -> executor -> planner -> executor

Zydus has 41 recalls since 2024 in the structured data and no passages in the corpus at all.
The plan is well formed and executes cleanly; the docs node simply retrieves nothing.

An empty result is not an error — the retrieval was valid and the answer was genuinely empty —
so nothing used to treat it as a problem, and the reply came back as a fluent paragraph
explaining that nothing was found. The executor's report ("RAN but found no passages") is now
fed back verbatim and the question is planned again. The second plan matches the first,
because no other route exists. That is the correct outcome and not a free one: it costs a
round to establish.

The run ends `ok: false` with `E_NO_ANSWER` rather than prose about an empty result, which is
the honest end state for a question this corpus cannot answer.
