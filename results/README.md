# Agent interaction traces

Three end-to-end runs, captured with `cli.answer(...)` and committed verbatim. Every one is
the complete forensic record: what each agent was asked, what it returned, which node ran in
which wave, and why anything failed.

Reproduce any of them with:

    python cli.py "<the question>" --json

## success.json — both executors, with a dependency between them

> *which firms have the most shortages and what do their contracts say about termination*

    gate -> linker -> planner -> executor -> synthesizer

The planner returns two nodes and one edge: a `sql` node for the ranking, and a `docs` node
that **depends on it**, because "their contracts" is not answerable until the first node has
said whose. The executor runs them in two waves and hands the firms found by the first node
down the edge as scope for the second — which is the entire reason the edge carries data and
not just order. Run the document search unscoped and it retrieves termination clauses from
the whole corpus, answering fluently about the wrong companies.

Worth reading in this trace: `stage[2]` (the DAG, with `depends_on`), and the executor's
`waves`, which show the serialisation was necessary rather than incidental.

## failure_capability_gap.json — the refusal that matters most

> *what did each shortage cost us in lost revenue*

The data records that a shortage happened, not what it cost. There is no measure for this,
and the failure mode worth preventing is not a malformed plan — it is the NEAREST plan that
compiles. A record count returned here would be a number nothing downstream could tell was
wrong.

The refusal is structural, not a guess: `answerable: false` is a field in the SQL agent's
schema, so declining is something the model can express rather than something it has to
approximate by returning the closest thing that runs.

## failure_empty_then_replan.json — every node runs, nothing is found, the plan is reconsidered

> *what do Anthea Pharma's contracts say about termination for breach*

    gate -> linker -> planner -> executor -> planner -> executor

Anthea Pharma is a real firm in the structured data with no documents in the corpus. The
first plan is well formed and executes cleanly; the docs node simply retrieves nothing. An
empty result is not an error, so nothing used to treat it as a problem — the answer came back
as a fluent paragraph explaining that no contracts were found.

The second `planner` and `executor` entries are the replan: the executor's report ("RAN but
found no passages") is fed back verbatim and the question is planned again. Here the second
plan matches the first, because no other route exists — which is the correct outcome and not
a free one. It costs one extra round to establish.

The final answer is a refusal rather than prose about an empty result, which is the honest
end state for a question this corpus cannot answer.
