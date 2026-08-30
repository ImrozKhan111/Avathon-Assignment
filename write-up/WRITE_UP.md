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

The second needs the company's own words. Twenty documents, both kinds filed publicly with
the US Securities and Exchange Commission, which obliges listed companies to disclose what a
shareholder would want to know — so this is a supplier describing itself, on the record.
Fourteen are **supply agreements**, contracts between a manufacturer and its buyer, and they
carry most of the corpus at 717 of 924 passages: exclusivity, notice periods, remedies for
failed delivery, termination. Six are **risk-factor sections** of annual reports — a
company's own account of what could go wrong — where 53 of 207 passages concern supply, and
Pfizer's lists "recalls, supply disruptions or shortages" among its manufacturing risks. The
agreements were filed 2001–2006 and the risk factors 2012–2025, a gap section 4 returns to.

**Why agentic rather than one prompt or a classical model.** A classical model is the wrong
shape — this is retrieval and aggregation over data that already holds the answer, not
prediction. One prompt fails on two counts. 
**Context:** 69 column definitions, 924 passages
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

**Structured parsing** Chunk boundaries decide what retrieval can
find, so they come from the markup: the HTML is parsed into sections and blocks, and a chunk
is packed from whole blocks within one section, carrying its heading path and offsets.
Fixed-size splitting cuts mid-clause, and a passage spanning two obligations answers neither.

**Retrieval: BM25 and sentence embeddings, no vector database.** Sparse is SQLite FTS5, dense
is `all-MiniLM-L6-v2`, fused by reciprocal rank fusion — rank order only, so BM25 magnitudes
never have to be normalised against cosine similarity. At 924 chunks an ANN index would be
premature. Both halves are needed because people paraphrase: lexical search cannot reach a
passage that shares no words with the question, and the dense half is measured on exactly
that. Chunk vectors are computed at build time and committed, so only the question needs the
model.

**Orchestration on LangGraph.** `Send` with a dispatcher loop runs a dependency chain of any depth and SQLite checkpointer resumes a paused clarification across a process restart. CrewAI and AutoGen were
rejected: both model agents as conversational peers, and free-form inter-agent chat is the failure mode this design makes structurally impossible.

## 3. Results & error analysis

Nine evaluation suites. Deterministic: linker **29/29**, retrieval **18/18**, catalogue
**74/74**, plus 7/7 on questions that describe a column rather than name it ("recalls the
company chose to make itself" reaching `voluntary_mandated`). On questions worded without the
vocabulary of the passage answering them, fusion retrieves **3 of 6** against BM25's 1.
Against Haiku 4.5: planner **60/60**, SQL agent **55/55**, gate **34/39**. 432 unit tests,
~3s, offline.

**Failures found**

- *Silent row loss, and unguessable literals.* An unconditional `INNER JOIN` turned 20
  documents into 6 once a breakdown was added. `status = 'ongoing'` returned zero rows, which
  reads like a true absence; the prompt now carries complete value lists, and `availability`
  holds both `Unavailable` and `Unvailable`, the feed's own typo.

- *Entity is not group.* "Recalls for Pfizer" resolved to PFIZER, INC and returned 123 —
  correct at an exact match — while Hospira, "a Pfizer Company", holds 161 recalls of its own.
  Which reading is right depends on the question, so the answer states which it used.


## 4. Production & limitations

- **Coverage** The halves meet thinly. Risk factors overlap the FDA records in time; the
  agreements do not — the newest was filed in 2006, six years before the shortage feed
  begins, so they are evidence of what such contracts say rather than of the terms governing
  anything in the tables. Only a few firms carry enough of both sides to support a
  cross-source question at all. `python -m data.audit` reports this as queries, not claims.
- **No identity** No RBAC, ABAC or RLS or any other form of access control is established. App is designed to add these in the query plan and retrieval flows if required.
- **Regression testing.** Evaluation runs do not persist as a result, nothing measures
  latency, and neither the cases nor the checks carry a version.
- **Retrieval stops at fusion; entity linking stops at companies.** RRF is rank fusion, not
  reranking. ORG links 312 of 1,398 mentions; DRUG links 8 of 251, because documents write
  brand names and the tables hold molecules.
- **Structured logs, no monitoring**, and an unversioned catalogue: latency, tokens and
  outcome are emitted per call but nothing aggregates them, and renaming a metric silently
  invalidates stored plans.
