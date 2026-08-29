"""DAG execution — topological waves, run in parallel, results threaded down the edges.

The planner produced a graph; this runs it. Two things make that more than a for-loop:

  * PARALLELISM. Nodes with no dependency between them are independent by construction —
    the planner said so by not drawing an edge — so a question needing a table lookup and a
    document search waits for one round trip, not two. The graph is walked in waves: every
    node in a wave has its dependencies satisfied by earlier waves, so a wave can be
    submitted to the pool all at once.

  * DEPENDENCIES CARRY DATA, not just order. A `depends_on` edge exists because the
    downstream node needs the upstream ANSWER — usually the entities only it can name. So
    the executor does not merely sequence them, it feeds the upstream rows into the
    downstream node's scope.

Connections: SQLite connections belong to the thread that made them, so each SQL node opens
its own and closes it. The retriever is shared behind a lock instead — it holds a prebuilt
LSA index over the whole corpus, and rebuilding that per thread would cost far more than the
serialisation it avoids. In practice a plan has at most one document node per wave, so the
lock is almost never contended.
"""
from __future__ import annotations
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor

from ..core import db
from ..core.errors import AgentError
from ..core import catalog, obs
from .planner import PlanNode, QueryDAG

MAX_WORKERS = 4


# How many distinct values of one dimension travel down an edge. Enough to carry a "top N"
# answer, bounded because the upstream node may legitimately return `MAX_LIMIT` rows and a
# thousand-element IN list is a prompt nobody can read and a query nobody meant.
MAX_HANDOFF_VALUES = 50


def scope_to_mentions(resolved: list[tuple[str, str]],
                      mentions: list[str]) -> list[tuple[str, str]]:
    """Narrow a whole-question resolution to the entities THIS node is about.

    Entities are linked once, for the question as a whole, which is right — resolution is
    expensive and belongs in one place. What was wrong was handing every node the whole list:
    both halves of "how many recalls does Hospira have and what does Teva's contract say"
    received both firms, and each executor had to infer which was its own from the question
    text. It usually managed. When it did not, the failure was a confident answer about the
    wrong company.

    An empty `mentions` means the node named nobody — it inherits from its upstream edge, or
    concerns no entity — so the full resolution is left alone rather than emptied. Narrowing
    to nothing would strip scope from every node a planner forgot to tag.
    """
    if not mentions or not resolved:
        return resolved
    want = {m.strip().lower() for m in mentions if m.strip()}
    kept = [(fid, surface) for fid, surface in resolved if surface.strip().lower() in want]
    return kept or resolved


def upstream_facts(rows: list[dict]) -> list[tuple[str, list[str]]]:
    """What an upstream node ESTABLISHED, as (dimension, values) the catalogue recognises.

    Every column an upstream query selected under a dimension alias is a fact the next node
    can be scoped by — a drug, a dosage form, a recall classification, a year, a firm. The
    hand-off used to be four hardcoded column names, all of them firm, so "which drugs are in
    shortage, and what do the contracts say about them" could carry nothing at all: the
    downstream node saw the question and none of the answer.

    Read from `catalog.DIMENSIONS` rather than listed here, so a dimension added to the
    catalogue is passable down an edge the moment it exists.
    """
    if not rows:
        return []
    out: list[tuple[str, list[str]]] = []
    for col in rows[0]:
        if col not in catalog.DIMENSIONS:
            continue
        seen: dict[str, None] = {}
        for r in rows:
            v = r.get(col)
            if v is not None and str(v).strip():
                seen.setdefault(str(v), None)      # de-duplicate, keep upstream ranking
            if len(seen) >= MAX_HANDOFF_VALUES:
                break
        if seen:
            out.append((col, list(seen)))
    return out


def entity_scope(facts: list[tuple[str, list[str]]]) -> tuple[list[str], list[str]]:
    """(ids, names) for scoping document retrieval, taken from the same facts.

    Ids beat names: they scope on who a passage is ABOUT rather than on who filed it, and
    they need no string matching. Which dimensions are ids and which are names comes from the
    column each one resolves to, not from a list kept here.
    """
    ids, names = [], []
    for dim, values in facts:
        col = catalog.DIMENSIONS.get(dim, "")
        if not col.startswith("firms.") and dim not in catalog.RAW_ENTITY_DIMENSIONS:
            continue
        if catalog.role(col) == "key":
            ids += values
        elif catalog.role(col) in ("categorical", None):
            names += values
    return ids, names


def render_rows(rows: list[dict], limit: int = 10) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0].keys())
    lines = [", ".join(f"{c}={r[c]}" for c in cols) for r in rows[:limit]]
    if len(rows) > limit:
        lines.append(f"... and {len(rows) - limit} more")
    return "\n".join(lines)


class Executor:
    def __init__(self, sql_agent, docs_agent, resolve_entities=None,
                 resolved_ids: list[str] | None = None,
                 max_workers: int = MAX_WORKERS):
        self.sql_agent = sql_agent
        self.docs_agent = docs_agent
        # Firm ids the linker resolved for THIS question, before any node ran. A document
        # node with an upstream SQL node gets its scope from that node's rows; one without —
        # "what does their contract say about breach", routed to documents alone — had no
        # scope at all and searched the whole corpus, which is the failure mention linking
        # exists to prevent. The linker already knew the answer; nothing was handing it over.
        self.resolved_ids = list(resolved_ids or [])
        # The entity linker: question -> [(firm_id, surface)]. Injected rather than imported
        # so this module never becomes a second place where entities get resolved.
        self.resolve_entities = resolve_entities or (lambda q, con: [])
        self.max_workers = max_workers
        self._retriever_lock = threading.Lock()

    # ---- one node --------------------------------------------------------------
    def _run_node(self, node: PlanNode, results: dict) -> dict:
        with obs.timer("node.run", node=node.id, kind=node.kind,
                       depends_on=len(node.depends_on)):
            return self._execute(node, results)

    def _execute(self, node: PlanNode, results: dict) -> dict:
        upstream = [results[d] for d in node.depends_on if d in results]

        if node.kind == "sql":
            con = db.connect()                       # per-thread; see module docstring
            try:
                resolved = scope_to_mentions(
                    self.resolve_entities(node.question, con), node.mentions)
                # Typed, not narrated. The rows used to be rendered into the question as
                # prose and the downstream agent had to read a table out of its own prompt
                # and reinvent the filter. These are catalogue dimension names with values,
                # so the plan can filter on them directly.
                established: list[tuple[str, list[str]]] = []
                for u in upstream:
                    for dim, values in upstream_facts(u.get("rows", [])):
                        established.append((dim, values))
                return self.sql_agent.run(node.question, con, resolved=resolved,
                                          subjects=node.subjects, established=established)
            finally:
                con.close()

        registrants: list[str] = []
        firm_ids: list[str] = []
        for u in upstream:
            ids, names = entity_scope(upstream_facts(u.get("rows", [])))
            firm_ids += ids
            registrants += names
        # An upstream node narrows to the firms IT found; with no upstream, the question's
        # own resolved entities are the scope.
        if not firm_ids:
            firm_ids = list(self.resolved_ids)
        with self._retriever_lock:
            return self.docs_agent.run(node.question, registrants=registrants,
                                       firm_ids=firm_ids or None)

    # ---- the walk --------------------------------------------------------------
    def run(self, dag: QueryDAG) -> tuple[dict, dict]:
        """Returns ({node_id: result}, trace). A node that fails does not abort the plan —
        its siblings may still answer the question, and a partial answer with the failure
        stated beats no answer at all. Dependents of a failed node are skipped, because
        running them unscoped is precisely the wrong-companies bug the edge prevents."""
        results: dict[str, dict] = {}
        failures: dict[str, dict] = {}
        waves: list[dict] = []

        for level, nodes in enumerate(dag.levels()):
            runnable, skipped = [], []
            for n in nodes:
                blocked = [d for d in n.depends_on if d in failures or d not in results]
                (skipped if blocked else runnable).append(n)
            for n in skipped:
                failures[n.id] = {"code": "E_SKIPPED",
                                  "message": "an earlier step this depends on did not run"}

            wave: dict = {"level": level, "ran": [n.id for n in runnable],
                          "skipped": [n.id for n in skipped]}
            if runnable:
                # The correlation id lives in a ContextVar, and a ContextVar does NOT cross
                # into a pool thread — every node logged `qid: "-"`, which defeats the one
                # thing the id exists for, since these are the lines that interleave.
                #
                # A COPY PER NODE, not one shared copy: `Context.run` refuses to be entered
                # twice at once, so passing the same context to every submission serialised
                # the wave and three concurrent nodes silently became one.
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(runnable))) as pool:
                    futures = {pool.submit(contextvars.copy_context().run,
                                           self._run_node, n, results): n
                               for n in runnable}
                    for fut, n in futures.items():
                        try:
                            results[n.id] = fut.result()
                        except AgentError as e:
                            failures[n.id] = {"code": e.code, "message": e.message,
                                              "context": e.context}
                        except Exception as e:                    # pragma: no cover
                            failures[n.id] = {"code": "E_INTERNAL", "message": str(e)[:200]}
            waves.append(wave)

        trace = {"waves": waves,
                 "nodes": {nid: r.get("trace", {}) for nid, r in results.items()},
                 "failures": failures}
        return results, trace
