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
import threading
from concurrent.futures import ThreadPoolExecutor

from . import db
from .errors import AgentError
from .planner import PlanNode, QueryDAG

MAX_WORKERS = 4


def firm_names_from(rows: list[dict]) -> list[str]:
    """The entity columns an upstream SQL node can supply to a downstream document node.
    Reads catalogue dimension names rather than guessing at column titles."""
    if not rows:
        return []
    out: list[str] = []
    for col in ("firm", "recall_firm", "registrant", "parent"):
        if col in rows[0]:
            out += [str(r[col]) for r in rows if r.get(col)]
    # de-duplicate, preserve order — the ranking from the upstream query is meaningful
    seen: set[str] = set()
    return [x for x in out if not (x in seen or seen.add(x))]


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
        upstream = [results[d] for d in node.depends_on if d in results]

        if node.kind == "sql":
            con = db.connect()                       # per-thread; see module docstring
            try:
                resolved = self.resolve_entities(node.question, con)
                question = node.question
                if upstream:
                    context = "\n\n".join(
                        render_rows(u.get("rows", [])) for u in upstream if u.get("rows"))
                    if context:
                        question = (f"{node.question}\n\nAlready established by an earlier "
                                    f"step:\n{context}")
                return self.sql_agent.run(question, con, resolved=resolved,
                                          subjects=node.subjects)
            finally:
                con.close()

        registrants: list[str] = []
        firm_ids: list[str] = []
        for u in upstream:
            rows = u.get("rows", [])
            registrants += firm_names_from(rows)
            # Resolved ids beat names: they scope on who a passage is ABOUT rather than on
            # who filed it, and they need no string matching at all.
            firm_ids += [str(r["firm_id"]) for r in rows if r.get("firm_id")]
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
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(runnable))) as pool:
                    futures = {pool.submit(self._run_node, n, results): n for n in runnable}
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
