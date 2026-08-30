# Inter-agent message schema

Every message between agents is a **pydantic model**, and the same model does three jobs: it
is the JSON Schema the sampler is constrained to, the validator applied to what comes back,
and the type the next agent receives. One definition, so a field cannot be added to the wire
format and forgotten in the parser.

There is no free-form text on any hop. An agent that wants to say "I cannot do this" has a
FIELD for it (`answerable: false`, `blocked: true`) rather than having to approximate it with
the nearest output that parses — which is how a system produces a confident answer to a
question it cannot answer.

    gate ──question──▶ linker ──resolved ids──▶ planner ──DAG──▶ executor ──rows/passages──▶ synth

Schemas are derived from the model at import (`llm.json_schema_for`), stripped of the
keywords `output_config.format` rejects, and sent with the request. A hallucinated metric
name is therefore not a wrong answer — it is a token the sampler cannot emit.

---

## 1. Gate → `GateOutput`

Guardrails, scope and conversational reframing in one call.

| field | type | notes |
|---|---|---|
| `blocked` | bool | |
| `block_stage` | `"" \| "injection" \| "scope" \| "cancelled"` | closed set; there is no `"sql"` stage — see below |
| `block_reason` | str | shown to the user |
| `question` | str | ONE self-contained question; never decomposed here |
| `mentions` | list[str] | entity SURFACES, unresolved |
| `rewritten_from_history` | bool | |
| `notes` | str | |

```json
{"blocked": false, "block_stage": "", "block_reason": "",
 "question": "how many recalls does Hospira have",
 "mentions": ["Hospira"], "rewritten_from_history": true,
 "notes": "resolved 'they' against the previous turn"}
```

`mentions` are surfaces, never ids: resolution is the linker's job and duplicating it here
would give the system two entity resolvers that drift apart.

## 2. Linker → `[(firm_id, surface)]`

Not a model call. Staged matching (exact → shorthand → fuzzy) with an explicit
`pending_sme` outcome when two candidates score equally — the human-in-the-loop checkpoint.

```json
[["FIRM-hospira-inc", "Hospira"]]
```

## 3. Planner → `QueryDAG`

One question into a typed dependency graph. Knows the boundary between the two executors and
nothing about columns.

| field | type | notes |
|---|---|---|
| `nodes[].id` | str | unique within the plan |
| `nodes[].kind` | `"sql" \| "docs"` | which executor runs it |
| `nodes[].question` | str | self-contained, addressed to that executor |
| `nodes[].depends_on` | list[str] | ids whose RESULTS this node needs |
| `nodes[].subjects` | list[str] | table names — the coarse half of two-stage retrieval |
| `nodes[].mentions` | list[str] | the surfaces THIS node is about |
| `notes` | str | |

```json
{"nodes": [
   {"id": "top_firms", "kind": "sql", "depends_on": [], "subjects": ["shortages"],
    "mentions": [], "question": "which firms have the most shortage records"},
   {"id": "termination", "kind": "docs", "depends_on": ["top_firms"], "subjects": [],
    "mentions": [], "question": "what do those firms' filings say about manufacturing risk"}],
 "notes": "the second node needs the first's answer"}
```

Acyclicity, unique ids and resolvable edges are validated here, so the executor is a plain
topological walk with no defensive code.

## 4. Executor edge → typed facts

What travels **along** an edge, not a message to a model:

```json
[["firm", ["Hospira, Inc.", "Fresenius Kabi Compounding, LLC"]],
 ["firm_id", ["FIRM-hospira-inc", "FIRM-fresenius-kabi-compounding"]]]
```

`(dimension, values)` pairs the downstream plan can filter on with `in`. Earlier these were
rendered into the downstream question as prose, which asked the model to read a table out of
its own prompt and reinvent the filter.

## 5. SQL agent → `WireQueryPlan`

The only agent that sees column definitions. It produces a plan, never SQL.

| field | type | notes |
|---|---|---|
| `answerable` / `unanswerable_reason` | bool / str | the escape hatch |
| `metrics` | list[MetricName] | enum closed over the catalogue |
| `measures` | list[{agg, column, distinct}] | composed at runtime; both halves closed |
| `grain` | GrainName | "" derives it |
| `dimensions` / `filters` | list | catalogue names only |
| `order_by` `descending` `limit` `include_unmatched` `notes` | | |

```json
{"answerable": true, "unanswerable_reason": "",
 "metrics": ["recall_count"], "measures": [], "grain": "",
 "dimensions": [], "filters": [{"field": "firm_id", "op": "=",
                                "values": ["FIRM-hospira-inc"]}],
 "order_by": "", "descending": true, "limit": 1,
 "include_unmatched": false, "notes": "one resolved firm, so no grouping"}
```

Declining looks like this — and is a first-class outcome, not an error:

```json
{"answerable": false,
 "unanswerable_reason": "This data records that a shortage happened, not what it cost.",
 "metrics": [], "measures": [], "grain": "", "dimensions": [], "filters": [],
 "order_by": "", "descending": true, "limit": 1, "include_unmatched": false,
 "notes": "no measure expresses cost; the nearest compiling plan would mislead"}
```

## 6. Docs agent → citations

Hybrid retrieval (BM25 + LSA, fused by RRF), scoped by the ids on its edge.

```json
{"kind": "docs",
 "citations": [{"chunk_id": "CONTRACT-000088616304000010#022",
                "doc_id": "CONTRACT-000088616304000010",
                "heading": "ARTICLE 11 TERM AND TERMINATION", "score": 0.031}]}
```

## 7. Synthesizer → `Answer`

| field | type | notes |
|---|---|---|
| `answer` | str | prose with `{{table:node_id}}` placeholders and `[chunk_id]` citations |
| `tables_used` | list[str] | |
| `citations_used` | list[str] | |

```json
{"answer": "Hospira has {{table:hospira_recalls}} recalls on record [CONTRACT-...#022].",
 "tables_used": ["hospira_recalls"], "citations_used": ["CONTRACT-...#022"]}
```

**No number in the answer passes through a model.** Placeholders are replaced with rendered
tables from executor state after the call, and citations are checked against what retrieval
actually returned — a fabricated one is stripped and the sentence kept.

## 8. Extractor → `Extraction` (offline only)

```json
{"entities": [{"text": "Baxter Healthcare Corporation", "type": "ORG",
               "evidence": "supplied by Baxter Healthcare Corporation under",
               "confidence": "high"}],
 "proposed_types": []}
```

---

## Why there is no `"sql"` block stage

The gate used to refuse questions containing SQL. Nothing in this system executes SQL that
arrives in a question — the compiler builds parameterised SQL from a typed plan, so the worst
string a question can carry ends up as a bound parameter:

    WHERE firms.name = ?     ["x'; DROP TABLE recalls; --"]     17,897 rows still there

The check refused answerable questions to prevent something that could not happen, so it was
removed and `select count(*) from shortages` is now translated into "how many shortages are
there" and answered.
