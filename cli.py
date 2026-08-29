#!/usr/bin/env python3
"""Ask a question about the FDA drug-supply data; get an answer from the tables, the
documents, or both.

    python cli.py "which firms have the most drug shortages"
    python cli.py "what reasons does FDA give for shortages"
    python cli.py "what is the remedy if a supplier delivers late"     # documents
    python cli.py "Class I recalls by firm" --json                     # + forensic trace

Conversations need --session, because a follow-up is not a question on its own:

    python cli.py --session "" "how many shortages does Hospira have"
    python cli.py --session ab12cd34ef56 "and what about its recalls"

The gate prints the session id to stderr; pass it back to continue the conversation.

Five nodes, and the boundary between each pair is the design:

    gate       guardrails, scope, and reframing a follow-up into a standalone question
    linker     surface mentions -> firm ids, ONCE; stops and asks when it cannot be sure
    planner    that question -> a typed dependency DAG of {sql | docs} nodes
    executors  independent nodes run concurrently; a dependent one is scoped by its
               upstream's rows, which is why "their contracts" searches the right firms
    synthesis  prose from the model, every figure substituted from executor state

The structured path is question → QueryPlan → semantic checks → compiled SQL → rows: the
model only ever fills a typed plan, never writes SQL, and a rejected plan goes back once with
the typed error attached. Document questions go through hybrid retrieval (BM25 + dense, fused
with RRF) and answer with cited chunks, every citation checked against what was retrieved.
Every failure returns a typed error with a user message and a forensic trace.

Needs ANTHROPIC_API_KEY in .env or the environment. `pytest -q` does not.
"""
from __future__ import annotations
import sys
import json

from triage import db, retrieval
from triage.docs_agent import DocsAgent
from triage.entities import linker
from triage.executor import Executor
from triage.gate import Gate
from triage.llm import Claude
from triage.planner import Planner
from triage.sql_agent import SQLAgent
from triage.synthesizer import Synthesizer
from triage.errors import AgentError, ClarificationNeeded
from triage.session import Session

_retriever = None


def _get_retriever():
    """Built once per process, on its own thread-shareable connection: the DAG executor runs
    document nodes on worker threads, and SQLite connections are bound to the thread that
    created them. Safe because the executor serialises retriever access behind a lock."""
    global _retriever
    if _retriever is None:
        _retriever = retrieval.Retriever(db.connect(check_same_thread=False))
    return _retriever


def answer(question: str, k: int = 5, session: Session | None = None) -> dict:
    """gate -> link -> plan -> DAG -> {sql | docs} -> synthesis.

    `session` carries the conversation. Without one every question is a first turn, which is
    correct for a one-shot invocation and wrong for anything a person would call a
    conversation — "and what about its recalls" needs the turn before it to mean anything.
    """
    trace = {"question": question, "stage": []}
    con = db.connect()
    turn = None
    try:
        doc_types = [r[0] for r in con.execute("SELECT DISTINCT doc_type FROM documents")]
        # One client per node, so the model can differ where measurement says it must.
        # See triage/llm.py NODE_MODELS.
        llm = Claude(node="gate")

        # NODE 1 — the gate. Guardrails, scope and conversational reframing in one call.
        # Everything after this may assume the text is in scope and SELF-CONTAINED.
        gate = Gate(llm, doc_types=doc_types)
        try:
            gated = gate.check(question, history=session.history() if session else [])
        except AgentError as e:
            if session:
                session.record(question, question, "", [], blocked=True,
                               block_stage=e.context.get("stage", e.code))
            raise
        trace["stage"].append({"node": "gate", **gated.as_trace()})

        # NODE 2 — the linker. ONCE, here, from the gate's own mentions rather than from
        # text the planner rewrote. This is also the last point where asking the user is
        # cheap: a mention matching five firms equally well is not something to guess past.
        resolution = linker.resolve(con, gated.mentions)
        trace["stage"].append({"node": "linker", **resolution.as_trace()})

        unresolved = resolution.needs_user()
        if unresolved:
            q, options = linker.clarification_for(unresolved[0])
            pending = {"agent": "entity_linker", "node": None,
                       "question": q, "options": options,
                       "surface": unresolved[0].surface,
                       "status": unresolved[0].status}
            if session:
                # Recorded as blocked-but-pending: it stays in history precisely because the
                # next turn is almost certainly the answer to it, and the gate resolves that
                # reference with the same machinery it uses for "and what about its recalls".
                session.record(question, gated.normalized, gated.question, gated.mentions,
                               pending=pending, blocked=True, block_stage="clarify")
            raise ClarificationNeeded(q, **pending)

        if session:
            turn = session.record(question, gated.normalized, gated.question, gated.mentions)
            if turn.closed_clarifications:
                trace["stage"].append(
                    {"node": "session", "closed_clarifications": turn.closed_clarifications})

        # NODE 3 — the planner. What work does this imply, and what depends on what? It
        # knows the BOUNDARY between the two executors and nothing about columns.
        dag, ptrace = Planner(Claude(node="planner"), doc_types=doc_types).plan(
            gated.question, gated.mentions)
        trace["stage"].append({"node": "planner", **ptrace})

        # NODE 4 — execution. Independent nodes run concurrently; a dependent node receives
        # the upstream rows so it can scope itself to the entities they named.
        resolved = resolution.resolved()
        executor = Executor(SQLAgent(Claude(node="sql")),
                            # `con` is what enables mention-level scoping — without it the
                            # branch that uses it is unreachable, which is exactly what
                            # happened: the parameter was added and never passed.
                            DocsAgent(_get_retriever(), k=k,
                                      con=db.connect(check_same_thread=False)),
                            resolve_entities=lambda _q, _con: resolved,
                            resolved_ids=[fid for fid, _surface in resolved])
        results, etrace = executor.run(dag)
        trace["stage"].append({"node": "executor", **etrace})

        tables: dict[str, list[dict]] = {}
        citations: list[dict] = []
        plans: list[tuple[str, dict]] = []
        for node in dag.nodes:
            r = results.get(node.id)
            if r is None:
                continue
            if r["kind"] == "sql":
                tables[node.id] = r["rows"]
                plans.append((node.id, r["plan"].model_dump(mode="json")))
            else:
                citations += r["citations"]

        if not tables and not citations:
            fail = etrace["failures"]
            nid, first = next(iter(fail.items()), (None, {}))
            msg = first.get("message") or "Nothing in the tables or the documents matched."
            # Record WHICH agent stopped us, not just that something did. A capability gap
            # from the SQL agent and an empty retrieval are the same "no answer" to a user
            # and completely different problems to whoever has to fix it.
            if session and turn is not None and nid:
                kind = {n.id: n.kind for n in dag.nodes}.get(nid, "sql")
                session.record(question, gated.normalized, gated.question, gated.mentions,
                               pending={"agent": f"{kind}_agent", "node": nid,
                                        "question": msg, "options": [],
                                        "status": first.get("code", "E_NO_ANSWER")},
                               blocked=True, block_stage="capability")
            return {"ok": False, "code": first.get("code", "E_NO_ANSWER"),
                    "answer": msg, "failed_agent": nid, "trace": trace}

        # NODE 5 — synthesis. The model chooses what to say; every figure is substituted
        # from executor state, so no number in the answer has passed through a model.
        synth = Synthesizer(Claude(node="synth")).run(gated.question, tables, citations, etrace["failures"])
        trace["stage"].append({"node": "synthesizer", **synth["trace"]})

        out = {"ok": True, "answer": synth["answer"], "tables": tables,
               "citations": citations, "plans": plans, "trace": trace,
               "route": "+".join(sorted({n.kind for n in dag.nodes}))}
        if session and turn is not None:
            session.annotate_answer(turn.ord, _summarise(out))
        return out

    except AgentError as e:
        trace["stage"].append({"node": "error", "code": e.code, "context": e.context})
        return {"ok": False, "code": e.code, "answer": e.message,
                "options": e.context.get("options"), "trace": trace}
    except Exception as e:
        trace["stage"].append({"node": "error", "code": "E_INTERNAL", "detail": str(e)[:300]})
        return {"ok": False, "code": "E_INTERNAL", "answer": str(e).splitlines()[0],
                "trace": trace}
    finally:
        con.close()


def _summarise(res: dict, limit: int = 200) -> str:
    """One line of what was answered, for the next turn's context. Deliberately lossy — this
    is an antecedent for a pronoun, not a record of the result."""
    bits = []
    for _nid, rows in (res.get("tables") or {}).items():
        if not rows:
            continue
        cols = list(rows[0].keys())
        bits.append("; ".join(", ".join(f"{c}={_cell(r[c])}" for c in cols)
                              for r in rows[:3]))
    if res.get("citations"):
        bits.append(f"{len(res['citations'])} cited passages")
    return "; ".join(bits)[:limit] or "(no result)"


def _cell(v) -> str:
    if v is None:
        return "—"                                  # NULL is data here; show it as absent
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    s = str(v)
    return s if len(s) <= 46 else s[:45] + "…"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    show_json = "--json" in argv
    session_id = None
    args = [a for a in argv[1:] if a != "--json"]
    if "--session" in args:
        i = args.index("--session")
        session_id = args[i + 1] if i + 1 < len(args) else ""
        del args[i:i + 2]
    question = " ".join(args)

    session = Session(session_id or None) if session_id is not None else None
    try:
        res = answer(question, session=session)
    finally:
        if session:
            print(f"[session {session.session_id}]", file=sys.stderr)
            session.close()

    print(f"Q: {question}\n")
    if not res["ok"]:
        print(f"  [{res['code']}] {res['answer']}")
        for i, o in enumerate(res.get("options") or [], 1):
            print(f"    {i}. {o['name']}   ({o['firm_id']})")
    else:
        print(res["answer"])
        if res.get("citations"):
            print("\nSources")
            for c in res["citations"]:
                src = c["registrant"] or c["title"] or c["doc_id"]
                print(f"  [{c['chunk_id']}]  {c['doc_type']} · {src}")
    if show_json:
        print("\n--- trace ---")
        print(json.dumps(res["trace"], indent=2, default=str))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
