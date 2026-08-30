**Imroz Khan — Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain Risk & Optimization)**

# Supplier risk: FDA records, and what the supplier discloses about it

## 1. Problem & domain

Supplier due diligence asks two questions: which suppliers are failing and how badly, and then,
for the one that matters, has the company disclosed anything about it itself?

The first is answerable from FDA records — a snapshot pulled on 27 August 2026, recalls reaching back to 2006 and shortages to 2012, both running to that month. A **shortage** is a
manufacturer telling the FDA it cannot supply a drug — 1,624 of them, each carrying why
(demand rose, manufacturing failed, the product was discontinued), whether the drug is
unavailable outright or merely limited, and its therapeutic area. A **recall** is a product
already on the market being pulled back — 17,897, graded by how much harm the defect could
do: Class I means a reasonable probability of serious injury or death, Class III is unlikely
to cause any. 1,739 are Class I, and almost all recalls are the firm's own decision rather
than FDA-mandated. Both resolve to 1,440 firms.

The second needs the company's own words: six **risk-factor sections** of annual reports,
filed 2012–2025 with the US Securities and Exchange Commission, which obliges listed
companies to disclose what a shareholder would want to know. This is a supplier's own account
of what could go wrong, on the record — 207 passages, of which 53 concern supply. Pfizer's
lists "recalls, supply disruptions or shortages" among its manufacturing risks.

The corpus also held fourteen EX-10 supply agreements. They were removed rather than
explained: every one was filed 2001–2006, at least six years before the shortage feed begins,
and none is a contract the reader is party to, so joining one to a 2026 shortage produced
fluent answers about nothing. That cost 78% of the passages. Deleting a premise that does not
hold is cheaper than carrying a caveat that says so.

**Why agentic rather than one prompt or a classical model.** A classical model is the wrong
shape — this is retrieval and aggregation over data that already holds the answer, not
prediction. One prompt fails on two counts. 
**Context:** 69 column definitions, 207 passages
and a conversation do not fit, and stuffing them degrades the answer long before it truncates.
Information has to arrive progressively — the planner sees table subjects but no columns, the
SQL agent sees a catalogue slice chosen for its question, the document agent only passages scoped
to the firm it was asked about.

## 2. Approach & algorithm decisions

![Build time, the artefacts it produces, and which agent reads which](architecture.png)

**A typed plan, not generated SQL.** A typed plan separates intent from execution artefact, a plan is easy to work with and the llm can be constrained to only emit join type not how to be joined (read deterministically), metric definitions (SQL string added dynamically - reproducible) , easy to add security checks (no cross joins, max limits, join depth, rls etc) by processing the query plan before compiling SQL.

**A typed DAG, not a router.** A router picks one path per question. Some questions need both paths and an edge between them. The DAG makes that dependency explicit and validated
— acyclicity, unique ids, resolvable edges, a node cap — so the executor is a topological walk
with no defensive code, and independent nodes run concurrently by construction.

**Entity linking with provenance.** 
Document mentions are linked to the ids in the structured data where possible, making both halves addressable by one
key. Each mention stores its evidence sentence, which pays two ways: an ambiguous link
becomes a question a person can adjudicate, and a citation traces to the sentence justifying
it.

**Structured parsing** Chunk boundaries decide what retrieval can find, so they come from the
markup rather than a word count: the filing is parsed into blocks and a chunk packs whole
blocks, keeping the character offsets a citation resolves against. Fixed-size splitting cuts
mid-clause, and a passage spanning two risks answers neither. An Item 1A extract is flattened
prose declaring no sections, so headings come back empty — here the machinery earns its place
on block boundaries and offsets, not on hierarchy.

**Retrieval: BM25 and sentence embeddings, no vector database.** Sparse is SQLite FTS5, dense
is `all-MiniLM-L6-v2`, fused by reciprocal rank fusion — rank order only, so BM25 magnitudes
never have to be normalised against cosine similarity. At 207 chunks an ANN index would be
premature. The dense half is there because people paraphrase and lexical search cannot reach
a passage sharing no words with the question — on this corpus that is an argument rather than
a result, and section 3 says so. Chunk vectors are computed at build time and committed, so
only the question needs the model.

**Orchestration on LangGraph.** `Send` with a dispatcher loop runs a dependency chain of any depth and SQLite checkpointer resumes a paused clarification across a process restart. CrewAI and AutoGen were
rejected: both model agents as conversational peers, and free-form inter-agent chat is the failure mode this design makes structurally impossible.

## 3. Results & error analysis

Nine evaluation suites. Deterministic: linker **29/29**, retrieval **18/18**, catalogue
**74/74**, plus 7/7 on questions that describe a column rather than name it ("recalls the
company chose to make itself" reaching `voluntary_mandated`). Against Haiku 4.5: planner
**60/60**, SQL agent **55/55**, gate **34/39**. 433 unit tests, ~3s, offline.

**The dense half is not earning its keep here.** On six questions worded without the
vocabulary of the passage that answers them, BM25 and the embedder tie at 3 of 6 in the top
five and fusing them scores 2 — RRF spends a slot on a candidate neither ranked highly. The
same eval on the deleted contracts had fusion ahead 3 to 1. One genre and 207 passages is too
small a corpus to separate two retrievers, which is the honest reading; both are kept because
the cost is a matmul, and the eval is the thing that would say when it stops being worth it.

**Failures found**

- *Silent row loss, and unguessable literals.* An unconditional `INNER JOIN` dropped every
  document whose registrant is not in the firm table, the moment a breakdown was added. `status = 'ongoing'` returned zero rows, which
  reads like a true absence; the prompt now carries complete value lists, and `availability`
  holds both `Unavailable` and `Unvailable`, the feed's own typo.

- *Entity is not group.* "Recalls for Pfizer" resolved to PFIZER, INC and returned 123 —
  correct at an exact match — while Hospira, "a Pfizer Company", holds 161 recalls of its own.
  Which reading is right depends on the question, so the answer states which it used.


## 4. Production & limitations

- **Coverage** The halves now meet in time — filings 2012–2025 against feeds running to 2026
  — but narrowly in companies. Six registrants disclose against 1,440 firms in the tables;
  60 are named somewhere in a filing, and two carry enough of both sides to support a
  cross-source question comfortably. `python -m data.audit` reports this as queries, not
  claims, and should be run before believing any framing including this one.
- **No identity** No RBAC, ABAC or RLS or any other form of access control is established. App is designed to add these in the query plan and retrieval flows if required.
- **Regression testing.** Evaluation runs do not persist as a result, nothing measures
  latency, and neither the cases nor the checks carry a version.
- **Retrieval stops at fusion; entity linking stops at companies.** RRF is rank fusion, not
  reranking. ORG links 41 of 124 entities; DRUG links 4 of 57, because filings write brand
  names and the tables hold molecules.
- **Structured logs, no monitoring**, and an unversioned catalogue: latency, tokens and
  outcome are emitted per call but nothing aggregates them, and renaming a metric silently
  invalidates stored plans.
