**Imroz Khan — Track A (Agentic / Multi-Agent AI) · Scenario S1 (Supply Chain Risk & Optimization)**

# Supplier risk: FDA records, and what the supplier discloses about it

## 1. Problem & domain

Supplier due diligence asks two questions: which suppliers are failing and how badly, and then,
for the one that matters, has the company disclosed anything about it itself?

The first is answerable from FDA records (structured data) — 17,897 recalls, 1,624 shortages, 1,440 resolved
firms, current to August 2026. The second needs the company's own words, and 53 of 207
risk-factor passages carry them: Pfizer's 10-K lists "recalls, supply disruptions or
shortages" among its manufacturing risks (unstructured data).

**Why agentic rather than one prompt or a classical model.** A classical model is the wrong
shape — this is retrieval and aggregation over data that already holds the answer, not
prediction. One prompt fails on two counts. **Context:** 69 column definitions, 924 passages
and a conversation do not fit, and stuffing them degrades the answer long before it truncates.
Information has to arrive progressively — the planner sees table subjects but no columns, the
SQL agent sees a catalogue slice chosen for its question, the document agent only passages scoped
to the firm it was asked about.

## 2. Approach & algorithm decisions

*`write-up/architecture.svg` shows the whole system on one page: what the offline build produces, and which agent reads which artefact.*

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

**Retrieval: BM25 and sentence embeddings, no vector database.** Sparse is SQLite FTS5; dense
is `all-MiniLM-L6-v2`; the two fuse with reciprocal rank fusion, which uses rank order only and
so avoids normalising BM25 magnitudes against cosine similarity. FAISS, Chroma and pgvector
were rejected on corpus size — 924 chunks do not need an ANN index, and a 924×384 matmul is
microseconds. The dense half was originally TF-IDF into a truncated SVD, chosen to keep the
build model-free, and it was replaced once measured. On six questions phrased without the
vocabulary of the section that answers them, with the documents' own headings as ground truth:

    recall@5    bm25 1/6    lsa 0/6    embeddings 2/6    bm25+lsa 1/6    bm25+embeddings 3/6

LSA scores zero, and fusing it with BM25 was worse than BM25 alone at k=10 — it displaced good
candidates with noise. The failure is structural, not tuning: LSA learns co-occurrence from
924 chunks and cannot learn that "can the buyer end the deal early" means a termination
clause. The dependency is paid for where it is cheapest: vectors are built by `python -m
data.embed` and committed at 0.65 MB, so only the query needs the model, and `data.build`
never imports it.

**Orchestration on LangGraph.** `Send` with a dispatcher loop runs a dependency chain of any depth and SQLite checkpointer resumes a paused clarification across a process restart. CrewAI and AutoGen were
rejected: both model agents as conversational peers, and free-form inter-agent chat is the failure mode this design makes structurally impossible.

## 3. Results & error analysis

Nine evaluation suites. Deterministic: linker **29/29**, retrieval **18/18**, catalogue
**74/74** plus 7/7 on questions never naming the column they need. Against Haiku 4.5: planner
**60/60**, SQL agent **55/55**, gate **34/39**. 432 unit tests, ~3s, offline.

**Failures found, and how.** Three by evaluation; two by checking a question that worked.

- *Silent row loss, and unguessable literals.* An unconditional `INNER JOIN` turned 20
  documents into 6 once a breakdown was added. `status = 'ongoing'` returned zero rows, which
  reads like a true absence; the prompt now carries complete value lists, and `availability`
  holds both `Unavailable` and `Unvailable`, the feed's own typo.

- *Entity is not group.* "Recalls for Pfizer" resolved to PFIZER, INC and returned 123 —
  correct at an exact match — while Hospira, "a Pfizer Company", holds 161 recalls of its own.
  Which reading is right depends on the question, so the answer states which it used.

**Still uncovered: agreement between nodes** — two nodes can each be right about different
companies and synthesis will not notice.

## 4. Production & limitations

- **Coverage** Both halves describe the same firms in the
  same period, but only tens of firms and 16 places carry enough of both to support a cross-source question.
- **No identity** No RBAC, ABAC or RLS. Currently the app is personaless.
- **Regression testing.** Evaluation runs do not persist as a result, nothing measures
  latency, Neither the cases nor the checks carry a version.
- **Retrieval stops at fusion; entity linking stops at companies.** RRF is rank fusion, not
  reranking. ORG links 312 of 1,398 mentions; DRUG links 8 of 251, because documents write
  brand names and the tables hold molecules.
- **Structured logs, no monitoring**, and an unversioned catalogue: latency, tokens and
  outcome are emitted per call but nothing aggregates them, and renaming a metric silently
  invalidates stored plans.
