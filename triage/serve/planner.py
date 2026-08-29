"""The planner — one self-contained question into a typed dependency DAG.

The gate hands over a question and nothing else: no decomposition, no resolved entities.
This node decides what WORK that question implies, and it makes exactly one kind of
decision — which of the two executors each piece of work belongs to, and which pieces have
to wait for which others.

    sql   -> a governed aggregate over the FDA tables. Produces rows.
    docs  -> hybrid retrieval over supply agreements and risk disclosures. Produces passages.

Two things it deliberately does not know:

  * the catalogue. No metric names, no column definitions, no filter fields. Choosing
    `class_i_recall_count` over `recall_count` is the SQL agent's job, and it has the
    catalogue to do it with. If the planner knew the columns it would start writing plans,
    and every metric added to `catalog.py` would change the planner's prompt and invalidate
    its cache for no reason.
  * entities. It sees surface mentions; resolution happens per node, in the executor that
    needs an id.

Why a DAG and not a list. Some questions are two independent lookups:

    "how many recalls does Hospira have and what does their contract say about breach"
        sql(Hospira recalls)      docs(Hospira contract, breach)      <- run both at once

and some are genuinely sequential, because the second question is ABOUT the first's answer:

    "which firms have the most shortages and what do their contracts say about termination"
        sql(top firms by shortage count) ──▶ docs(termination clauses, for THOSE firms)

A flat list cannot tell those apart, and getting it wrong is not a style issue: run the
second case in parallel and the document search has no firms to scope to, so it retrieves
termination clauses from the whole corpus and the answer looks fine while being about the
wrong companies. The `depends_on` edge is what makes that distinction expressible, and it
is also what tells the executor which nodes may run concurrently.
"""
from __future__ import annotations
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from ..core.errors import PlanningError, TransientError
from ..core import catalog, prompts
from ..core.llm import json_schema_for

MAX_NODES = 6


def describe_executors(doc_types: list[str] | None = None) -> str:
    """What each executor can answer, GENERATED rather than typed out.

    This was hand-written prose, and it drifted exactly as the rest of this repo warns that
    hand-written lists do: `chunks` was a grain with a working metric that the planner had
    never been told existed, and 11 of 22 dimensions were unmentioned. A question about
    either was routed on a description that had quietly gone stale.

    Names only, never definitions. The planner must know that `state` is groupable, not that
    it is `recalls.state`, because choosing columns is the SQL agent's job and it has the
    catalogue to do it with. Feeding the planner column definitions would also mean every
    catalogue edit invalidates its prompt cache for no benefit.

    What stays hand-written is the part that is not derivable: what each executor
    fundamentally CANNOT do. That is a statement about its nature, not its contents.
    """
    # Every table, not just the ones a declared metric happens to name. Subjects used to be
    # derived from metric grains, which was true only while a metric existed per table;
    # trimming the declared list to the seven a person would actually say made `firms`,
    # `products`, `documents` and `chunks` invisible to the planner, so it would have stopped
    # routing "how many documents are there" to SQL at all. A runtime measure can aggregate
    # any table, so the set of things SQL can answer about IS the set of tables.
    grains = sorted(catalog.TABLES)
    subjects = "\n".join(f"            - {g}: {catalog.TABLE_DESC.get(g, '')}" for g in grains)

    # What KINDS of measure exist, read off the SQL each one compiles to — not their names.
    # The prompt two paragraphs below says "do not name measures, columns or filters", and
    # listing all 19 of them here would contradict it. It would also stop scaling: subjects
    # grow with the number of TABLES, measure names with the number of metrics, and at 300
    # metrics the second is a wall of text telling the planner things it must not use.
    sql_text = " ".join(m["sql"].upper() for m in catalog.METRICS.values())
    sql_text += " " + " ".join(a.upper() + "(" for a in catalog.AGGS)   # runtime aggregates
    kinds = [label for token, label in
             (("COUNT_DISTINCT(", "distinct counts"), ("COUNT(", "counts"),
              ("SUM(", "totals"), ("AVG(CASE", "rates"), ("AVG(", "averages"),
              ("MIN(", "minimums and maximums"))
             if token in sql_text]
    kinds = list(dict.fromkeys(kinds))          # dedupe, order preserved
    corpora = ", ".join(doc_types or ["supply_agreement", "risk_factors"])
    return (
        f'  "sql"   Governed aggregates over these subjects:\n{subjects}\n'
        f"          It can compute {', '.join(kinds)}, rank them, and group or filter by any\n"
        f"          of {len(catalog.DIMENSIONS)} attributes of those subjects. It returns rows of\n"
        f"          numbers. It CANNOT read or quote document text.\n\n"
        f'  "docs"  Retrieval over the document corpora: {corpora}.\n'
        f"          These are {catalog.TABLE_DESC.get('documents', '')}. It finds and quotes\n"
        f"          passages — contract obligations and remedies, and disclosed supply-chain\n"
        f"          risks. It returns cited text. It CANNOT count or aggregate."
    )


class PlanNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str                              # short, stable within one plan; referenced by edges
    kind: Literal["sql", "docs"]         # which executor runs it
    question: str                        # self-contained, addressed to that executor
    depends_on: list[str]                # ids whose RESULTS this node needs, not mere order
    # Which SUBJECTS this node is about — table names, never columns. The coarse half of a
    # two-stage retrieval: naming the tables first turns the column search from one flat
    # ranking over everything into a ranking within a handful of tables, which is the step
    # that makes a thousand columns tractable. It stays inside what the planner already
    # knows, since `describe_executors` has always listed the subjects by name.
    #
    # Recall-oriented on purpose: getting this wrong costs the answer, so the tables named
    # here are widened by the join graph downstream, and an empty list means "do not narrow".
    subjects: list[str] = []
    # The entity SURFACES this node concerns, copied from the question — never resolved here,
    # and never invented. Decomposition splits a question but the mentions used to stay
    # attached to the whole of it, so both halves of "how many recalls does Hospira have and
    # what does Teva's contract say" were handed BOTH names and each executor had to work out
    # which one was its own. Tagging them per node is the planner saying what it already knew
    # when it wrote the split.
    mentions: list[str] = []

    @field_validator("subjects", mode="after")
    @classmethod
    def _known_subjects(cls, v: list[str]) -> list[str]:
        for t in v:
            if t not in catalog.TABLES:
                raise ValueError(f"unknown subject {t!r}; valid: {sorted(catalog.TABLES)}")
        return v

    @field_validator("id", "question", mode="after")
    @classmethod
    def _nonblank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


class QueryDAG(BaseModel):
    """A validated execution plan. Every structural guarantee the executor relies on is
    checked here, so the executor can be a plain topological walk with no defensive code."""
    model_config = ConfigDict(extra="forbid")

    nodes: list[PlanNode]
    notes: str

    @model_validator(mode="after")
    def _well_formed(self) -> "QueryDAG":
        if not self.nodes:
            raise ValueError("a plan must contain at least one node")
        if len(self.nodes) > MAX_NODES:
            raise ValueError(f"a plan may not exceed {MAX_NODES} nodes")

        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("node ids must be unique")
        known = set(ids)
        for n in self.nodes:
            for dep in n.depends_on:
                if dep not in known:
                    raise ValueError(f"node {n.id!r} depends on unknown node {dep!r}")
                if dep == n.id:
                    raise ValueError(f"node {n.id!r} depends on itself")

        # Acyclicity is not a nicety — a cycle makes the executor loop forever, and no
        # amount of prompt instruction can guarantee the model never emits one.
        order = topological_order(self.nodes)
        if order is None:
            raise ValueError("the plan contains a dependency cycle")
        return self

    def by_id(self) -> dict[str, PlanNode]:
        return {n.id: n for n in self.nodes}

    def levels(self) -> list[list[PlanNode]]:
        """Nodes grouped into waves that may run concurrently: everything in level N has
        all of its dependencies satisfied by levels 0..N-1."""
        depth: dict[str, int] = {}
        index = self.by_id()
        for node in topological_order(self.nodes) or []:
            deps = [depth[d] for d in node.depends_on]
            depth[node.id] = 1 + max(deps) if deps else 0
        out: list[list[PlanNode]] = [[] for _ in range(max(depth.values(), default=-1) + 1)]
        for nid, d in depth.items():
            out[d].append(index[nid])
        return out


def topological_order(nodes: list[PlanNode]) -> list[PlanNode] | None:
    """Kahn's algorithm. Returns None on a cycle rather than raising, so the model
    validator can turn it into a readable error alongside the others."""
    index = {n.id: n for n in nodes}
    indegree = {n.id: len(n.depends_on) for n in nodes}
    dependents: dict[str, list[str]] = {n.id: [] for n in nodes}
    for n in nodes:
        for dep in n.depends_on:
            dependents[dep].append(n.id)
    # Stable: ties break on the order the model emitted, so the same plan always runs the
    # same way and a trace is comparable between runs.
    queue = [n.id for n in nodes if indegree[n.id] == 0]
    out: list[PlanNode] = []
    while queue:
        nid = queue.pop(0)
        out.append(index[nid])
        for d in dependents[nid]:
            indegree[d] -= 1
            if indegree[d] == 0:
                queue.append(d)
    return out if len(out) == len(nodes) else None


SCHEMA = json_schema_for(QueryDAG)

# The text lives in prompts/agents.yaml — see triage/prompts.py for why, and
# `python -m triage.core.prompts planner "<question>"` to see a full assembled request.
def system_prompt(doc_types: list[str] | None = None) -> str:
    return prompts.system("planner", executors=describe_executors(doc_types))


SYSTEM = system_prompt()


def build_user_prompt(question: str, mentions: list[str], feedback: str | None = None) -> str:
    parts = [f"QUESTION\n{question}"]
    if mentions:
        parts.append("ENTITIES MENTIONED (surface forms; resolution happens downstream)\n"
                     + ", ".join(mentions))
    if feedback:
        parts.append(
            "A PREVIOUS PLAN FOR THIS QUESTION FAILED. What went wrong, per node:\n"
            f"{feedback}\n"
            "Plan it DIFFERENTLY. Repeating the same graph will fail the same way. If a node "
            "asked the tables for something they do not hold, the documents may hold it — and "
            "the reverse. If a node depended on another that produced nothing, consider "
            "whether it needed to depend on it at all.")
    return "\n\n".join(parts)


class Planner:
    """`llm` must expose `json(system, user, schema) -> dict` — `triage.core.llm.Claude`, or a
    fake in tests."""

    def __init__(self, llm, doc_types: list[str] | None = None, effort: str | None = None):
        self.llm = llm
        self.system = system_prompt(doc_types)
        self.effort = effort

    def plan(self, question: str, mentions: list[str] | None = None,
             feedback: str | None = None) -> tuple[QueryDAG, dict]:
        """`feedback` is what went wrong last time, fed back for one more attempt.

        A plan can be structurally perfect and still be the wrong plan: it routes to the
        tables for something only the documents hold, or asks for a measure the catalogue
        does not have. Those failures are visible only AFTER execution, and until now nothing
        looked at them — `errors.py` had carried a `replan` flag since the beginning that
        precisely nothing read.
        """
        user = build_user_prompt(question, mentions or [], feedback)
        try:
            raw = self.llm.json(self.system, user, SCHEMA, effort=self.effort)
        except Exception as e:
            raise TransientError("The question could not be planned just now.",
                                 detail=f"{type(e).__name__}: {e}") from e
        try:
            dag = QueryDAG.model_validate(raw)
        except ValidationError as e:
            # Structurally impossible plans (a cycle, a dangling edge) are our problem, not
            # the user's — and they are worth retrying, because they are usually a slip
            # rather than a misunderstanding of the question.
            raise PlanningError("The question could not be turned into a runnable plan.",
                                errors=e.errors(include_url=False)) from e
        trace = {"nodes": [n.model_dump() for n in dag.nodes],
                 "levels": [[n.id for n in lvl] for lvl in dag.levels()],
                 "notes": dag.notes}
        return dag, trace
