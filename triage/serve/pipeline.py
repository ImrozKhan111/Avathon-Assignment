"""DAG execution on LangGraph — the same guarantees, from a library rather than from me.

WHAT THIS REPLACED, AND WHY. The previous executor was 171 lines: Kahn's algorithm, a thread
pool, per-node failure isolation, dependent skipping, and a hand-rolled context copy so log
lines stayed correlated across threads. All of it worked, and all of it was proved by twenty
tests I wrote against the cases I happened to think of. LangGraph does the same job with a
`Send` fan-out and a router, and it is exercised by rather more than twenty cases.

Three objections were checked before migrating, and two of them were wrong:

  * "Send fans out one level." False. A dispatcher that loops back on a conditional edge runs
    a dependency chain of any depth. Measured on a three-wave DAG: correct order, peak
    concurrency 3 inside a wave, 0.77s against a 0.75s serial floor.
  * "It cannot express a model-authored graph." False — that is exactly what `Send` is for.
  * "Its value is durable state I do not need." Half true, and the half that was wrong is the
    important one: a human-in-the-loop clarification IS a resume point, and the old code
    re-ran the whole pipeline to apply one word.

WHAT DID NOT MOVE, DELIBERATELY. Every validation stays where it was, because none of it
validates the GRAPH — `QueryDAG` checks a plan the planner produced, and the six SQL layers
check a plan the SQL agent produced. LangGraph offers pydantic state schemas, which validate
this module's own state and are a different thing entirely.

WHAT THE BUILD MUST NOT SEE. This module is `serve`-only. `python -m data.build` runs on four
packages and no network, and `tests/test_module_map.py` asserts that nothing in `core` or
`build` imports langgraph — an import added there would leak 24 transitive dependencies into
the build with nothing to notice.
"""
from __future__ import annotations
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..core import obs
from ..core.errors import AgentError
from .planner import PlanNode, QueryDAG

# A backstop, not a bound. Every real limit is a conditional edge with a counter in state;
# this only stops a miscounted one from spinning. Sized well above the deepest plan a
# six-node DAG can produce — one dispatch per wave, plus the workers in it.
RECURSION_LIMIT = 60


class RunState(TypedDict):
    """What the graph carries. The reducers are the interesting part: workers in one wave run
    concurrently and each returns its own slice, so `operator.or_` merges them without the
    nodes having to know about each other."""
    # The plan being executed. Carried IN state rather than closed over, so the graph object
    # is built once and reused across questions — a compiled graph is not cheap to rebuild.
    dag: QueryDAG
    qid: str                 # the question's correlation id, carried rather than ambient
    results: Annotated[dict, operator.or_]
    failures: Annotated[dict, operator.or_]
    waves: Annotated[list, operator.add]


def _plan_of(dag: QueryDAG) -> dict[str, PlanNode]:
    return {n.id: n for n in dag.nodes}


def _next_wave(state: "RunState") -> tuple[list[str], list[str]]:
    """(runnable, blocked) for this pass. Computed in one place because `dispatch` records
    the wave for the trace and `route` dispatches it, and two copies of this would be two
    chances for the trace to describe something other than what ran."""
    nodes = _plan_of(state["dag"])
    done = set(state["results"]) | set(state["failures"])
    runnable, blocked = [], []
    for nid, node in nodes.items():
        if nid in done:
            continue
        if any(d in state["failures"] for d in node.depends_on):
            blocked.append(nid)
        elif all(d in state["results"] for d in node.depends_on):
            runnable.append(nid)
    return sorted(runnable), sorted(blocked)


def build_graph(run_one):
    """`run_one(node, results) -> dict` does the actual work; this only decides what runs when.

    Injected rather than imported so the graph can be tested with a fake executor — the same
    reason the old executor took its agents as arguments.
    """

    def dispatch(state: RunState) -> dict:
        runnable, blocked = _next_wave(state)
        if not runnable and not blocked:
            return {}
        return {"waves": [{"level": len(state.get("waves", [])),
                           "ran": runnable, "skipped": blocked}]}

    def work(payload: dict) -> dict:
        node, results = payload["node"], payload["results"]
        # LangGraph runs workers on its own threads, so the correlation id has to travel in
        # the PAYLOAD — a ContextVar does not cross a thread boundary, and every node logged
        # `qid: "-"` until it did. Same failure as the old thread pool had; different owner.
        # The id arrives in the payload rather than from ambient state — LangGraph runs
        # workers on its own threads, and a ContextVar does not cross that boundary.
        with obs.timer("node.run", qid=payload.get("qid", "-"), node=node.id,
                       kind=node.kind, depends_on=len(node.depends_on)):
            try:
                return {"results": {node.id: run_one(node, results)}}
            except AgentError as e:
                # Caught HERE rather than left to propagate, because an exception fails the
                # whole superstep in LangGraph and a sibling's failure must not take this
                # node's answer with it. A partial answer that names what failed beats none.
                return {"failures": {node.id: {"code": e.code, "message": e.message,
                                               "context": e.context}}}
            except Exception as e:                                # pragma: no cover
                return {"failures": {node.id: {"code": "E_INTERNAL",
                                               "message": str(e)[:200]}}}

    def skip(payload: dict) -> dict:
        return {"failures": {payload["node_id"]: {
            "code": "E_SKIPPED",
            "message": "an earlier step this depends on did not run"}}}

    def route(state: RunState):
        """One wave per pass: everything whose dependencies have SUCCEEDED, plus everything
        whose dependencies have failed — the second set is skipped rather than run, because
        running a document node unscoped is the wrong-companies bug the edge exists to
        prevent."""
        nodes = _plan_of(state["dag"])
        runnable, blocked = _next_wave(state)
        if not runnable and not blocked:
            return END
        qid = state.get("qid", "-")
        return ([Send("work", {"node": nodes[n], "results": dict(state["results"]),
                               "qid": qid})
                 for n in runnable]
                + [Send("skip", {"node_id": n}) for n in blocked])

    g = StateGraph(RunState)
    g.add_node("dispatch", dispatch)
    g.add_node("work", work)
    g.add_node("skip", skip)
    g.add_edge(START, "dispatch")
    g.add_conditional_edges("dispatch", route, ["work", "skip", END])
    g.add_edge("work", "dispatch")          # loop back — the next wave
    g.add_edge("skip", "dispatch")
    return g.compile()


class Pipeline:
    """The executor's public shape, kept identical so callers did not change: `run(dag)`
    returns `({node_id: result}, trace)`."""

    def __init__(self, run_one):
        self.app = build_graph(run_one)

    def run(self, dag: QueryDAG, qid: str = "-") -> tuple[dict, dict]:
        state = {"results": {}, "failures": {}, "waves": [], "dag": dag, "qid": qid}
        out = self.app.invoke(state, {"recursion_limit": RECURSION_LIMIT,
                                      "max_concurrency": 4})
        results, failures = out["results"], out["failures"]
        trace = {"waves": out.get("waves", []),
                 "nodes": {nid: r.get("trace", {}) for nid, r in results.items()},
                 "failures": failures, "engine": "langgraph"}
        return results, trace
