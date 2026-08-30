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
               upstream's rows, which is why "their filings" searches the right firms
    synthesis  prose from the model, every figure substituted from executor state

The structured path is question → QueryPlan → semantic checks → compiled SQL → rows: the
model only ever fills a typed plan, never writes SQL, and a rejected plan goes back once with
the typed error attached. Document questions go through hybrid retrieval (BM25 + dense, fused
with RRF) and answer with cited chunks, every citation checked against what was retrieved.
Every failure returns a typed error with a user message and a forensic trace.

Needs ANTHROPIC_API_KEY in .env or the environment. `pytest -q` does not.
"""
from __future__ import annotations
import re
import sys
import time
import json

from triage.core import db, obs, retrieval
from triage.serve.docs_agent import DocsAgent
from triage.core import linker
from triage.serve.executor import Executor
from triage.serve.gate import Gate
from triage.core.llm import Claude
from triage.serve.planner import Planner
from triage.serve.sql_agent import SQLAgent
from triage.serve.synthesizer import Synthesizer
from triage.core.errors import AgentError, ClarificationNeeded
from triage.serve.conversation import reply_matches_option
from triage.serve.session import Session

_retriever = None


def _get_retriever():
    """Built once per process, on its own thread-shareable connection: the DAG executor runs
    document nodes on worker threads, and SQLite connections are bound to the thread that
    created them. Safe because the executor serialises retriever access behind a lock."""
    global _retriever
    if _retriever is None:
        _retriever = retrieval.Retriever(db.connect(check_same_thread=False),
                                         dense=_dense_index())
    return _retriever


def _dense_index():
    """The sentence-embedding index when this install has one, else None so retrieval falls
    back to LSA.

    Chosen HERE rather than inside `retrieval` because `retrieval` is shared with the offline
    build, and an import reaching from there into `serve` would make the build's dependency
    set a function of what the question path wants. Measured difference, on questions phrased
    without the vocabulary of the section that answers them: BM25+LSA scores 1/6 at recall@5,
    BM25+embeddings 3/6 (`python -m eval.run_paraphrase`).
    """
    try:
        from triage.serve import embedder
    except ImportError:
        return None
    return embedder.Embedded() if embedder.available() else None


# How many times a plan may be reconsidered after being run. ONE, for the same reason the
# SQL agent repairs once: a second failure is a different problem, and a loop that keeps
# replanning spends money converging on nothing.
MAX_REPLANS = 1


def replan_feedback(dag, results: dict, etrace: dict) -> str | None:
    """Why this plan is worth planning again — or None if it is not.

    Deterministic on purpose. Asking a model whether an answer is good enough puts the
    judgement in the same place that produced it, and the cases that matter are all
    structural: a node that raised, a node skipped because its dependency raised, and a node
    that ran cleanly and returned nothing.

    That last one is the reason this exists. An empty result is not an error — the SQL was
    valid and the rows were genuinely zero — so nothing anywhere treated it as a problem, and
    "which firms have the most shortages and what do their filings say" would return the
    firms with an empty document section and a fluent paragraph explaining that nothing was
    found. Often the documents did hold the answer and the plan had simply asked the
    wrong executor.

    Silent about a node that returned rows OR citations: that node did its job, and re-running
    a working plan to improve prose is not what a replan is for.
    """
    lines = []
    for node in dag.nodes:
        failed = etrace.get("failures", {}).get(node.id)
        if failed:
            lines.append(f"  [{node.id}] ({node.kind}) {node.question}\n"
                         f"      FAILED {failed.get('code', '')}: {failed.get('message', '')}")
            continue
        r = results.get(node.id)
        if r is None:
            continue
        empty = (not r.get("rows")) if r["kind"] == "sql" else (not r.get("citations"))
        if empty:
            found = "no rows" if r["kind"] == "sql" else "no passages"
            lines.append(f"  [{node.id}] ({node.kind}) {node.question}\n"
                         f"      RAN but found {found}")
    return "\n".join(lines) if lines else None


def _build_executor(k: int, resolution, qid: str = "-"):
    """A fresh executor per attempt. The retriever is shared and thread-safe; the database
    connections are not, so a replan must not reuse the ones a finished run closed.

    `qid` is threaded rather than read from ambient state: it has to reach a model client
    built here and a graph node running on a thread this function never sees."""
    resolved = resolution.resolved()

    def make():
        ex = Executor(SQLAgent(Claude(node="sql", trace_id=qid)),
                      # `con` is what enables mention-level scoping — without it the branch
                      # that uses it is unreachable, which is exactly what happened: the
                      # parameter was added and never passed.
                      DocsAgent(_get_retriever(), k=k,
                                con=db.connect(check_same_thread=False)),
                      resolve_entities=lambda _q, _con: resolved,
                      resolved_ids=[fid for fid, _surface in resolved],
                      trace_id=qid)
        return ex.run
    return make


def _option_named_outright(reply: str, options: list[dict]) -> int | None:
    """The index of the option this reply simply NAMES, or None if it does not name exactly
    one. Deterministic, and consulted before the gate's judgement.

    WHY THIS EXISTS. Clicking a button in the UI sends the option's name back as the next
    turn. That is not a question needing classification, and routing it through a model
    meant the button worked almost always — which is worse than never, because the failure
    is invisible until it happens in front of someone. Observed live: "Abbott Laboratories"
    was classified as a new question, re-entered the linker as a fresh surface, and came
    back asking again with a WIDER list (International Laboratories, Mylan Lab) because
    "laboratories" now matched on its own.

    The reply must be nothing BUT the option's name — every word it contains has to appear
    in that option. "Abbott Laboratories" chooses; "what about Abbott Laboratories'
    shortages" carries words the option does not have, so it stays a question for the gate.
    And a reply matching several options chooses none: "Abbott" is a subset of both Abbotts,
    which is the ambiguity we asked about in the first place.
    """
    words = set(re.findall(r"[a-z0-9]+", (reply or "").lower()))
    if not words:
        return None
    hits = [i for i, o in enumerate(options)
            if words <= set(re.findall(r"[a-z0-9]+", (o.get("name") or "").lower()))]
    return hits[0] if len(hits) == 1 else None


def _apply_clarification_answer(session, gated):
    """The user's choice, applied — or None if this turn is not an answer.

    Two ways in. A reply that names exactly one option is applied deterministically, because
    a choice we rendered as a button should not depend on a model call. Anything else — "the
    first one", "2", "the compounding pharmacy" — is the gate's to classify, and the matching
    rule then lives in `conversation.reply_matches_option`, which is also where the graph
    enforces it: one definition, so the suspended path and this one cannot disagree about
    whether a reply named the option it claims.
    """
    if session is None:
        return None
    turn = session.open_clarification()
    if turn is None or not turn.pending:
        return None
    options = turn.pending.get("options") or []

    i = _option_named_outright(gated.original, options)
    if i is None:
        if not gated.answers_clarification:
            return None
        i = gated.chosen_option - 1
        if not (0 <= i < len(options)):
            # The gate said this was an answer and then named an option that does not exist.
            # Falling through to the linker re-asks, which is the right failure: picking one
            # anyway would attribute the answer to a firm nobody chose.
            return None
        if not reply_matches_option(gated.original, options, i):
            return None
    return linker.Resolution.chosen(turn.pending.get("surface", ""),
                                    options[i]["firm_id"], options[i]["name"])


def answer(question: str, k: int = 8, session: Session | None = None) -> dict:
    """gate -> link -> plan -> DAG -> {sql | docs} -> synthesis.

    `session` carries the conversation. Without one every question is a first turn, which is
    correct for a one-shot invocation and wrong for anything a person would call a
    conversation — "and what about its recalls" needs the turn before it to mean anything.
    """
    # One correlation id per question. Every log line below carries it, which is the only
    # way to reassemble a run: the executor runs nodes on threads, so their lines interleave.
    qid = obs.new_question()
    started = time.perf_counter()
    obs.log("question.start", qid=qid, chars=len(question), k=k,
        multi_turn=session is not None)

    trace = {"question": question, "qid": qid, "stage": []}
    con = db.connect()
    turn = None
    try:
        doc_types = [r[0] for r in con.execute("SELECT DISTINCT doc_type FROM documents")]
        # One client per node, so the model can differ where measurement says it must.
        # See triage/llm.py NODE_MODELS.
        llm = Claude(node="gate", trace_id=qid)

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

        # ANSWERING OUR OWN QUESTION. When the previous turn asked the user to choose between
        # firms, this turn is usually the answer — and re-running the linker on "the first
        # one" resolves nothing and asks again, forever. The choice is applied from the
        # options the linker itself offered, which already carry the firm_id.
        #
        # The gate runs BEFORE any of that, deliberately: "actually, never mind, show me
        # shortages instead" must stay possible, and it only does while every reply passes
        # the guardrail before anything is resumed. `conversation.py` holds the same rule as
        # graph structure, for the path where the run is genuinely suspended.
        answered = _apply_clarification_answer(session, gated)
        if answered is not None:
            resolution = answered
            trace["stage"].append({"node": "linker", "resumed": True,
                                   **resolution.as_trace()})
        else:
            # NODE 2 — the linker. ONCE, here, from the gate's own mentions rather than from
            # text the planner rewrote. This is also the last point where asking the user is
            # cheap: a mention matching five firms equally well is not something to guess past.
            resolution = linker.resolve(con, gated.mentions)
            trace["stage"].append({"node": "linker", **resolution.as_trace()})

        unresolved = resolution.needs_user() if answered is None else []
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

        # NODE 3 — the planner, and NODE 4 — execution, together, because a plan is only
        # judged by running it.
        #
        # A plan can be structurally perfect and still be the wrong plan: it sends to the
        # tables something only the documents hold, or asks for a measure the catalogue does
        # not have. Nothing catches that before execution, and until now nothing caught it
        # after either — `errors.py` has carried a `replan` flag since the beginning that
        # precisely nothing read, so the first plan was always the last word.
        #
        # ONE retry, for the same reason the SQL agent gets one: a second failure is a
        # different problem, and a loop that keeps replanning burns money converging on
        # nothing. The failures are fed back verbatim so the planner is re-deciding with the
        # evidence rather than guessing again.
        planner = Planner(Claude(node="planner", trace_id=qid), doc_types=doc_types)
        executor_factory = _build_executor(k, resolution, qid)

        dag = ptrace = results = etrace = None
        feedback = None
        for attempt in range(MAX_REPLANS + 1):
            dag, ptrace = planner.plan(gated.question, gated.mentions, feedback=feedback)
            ptrace["attempt"] = attempt
            if feedback:
                ptrace["replanned_after"] = feedback
            trace["stage"].append({"node": "planner", **ptrace})

            results, etrace = executor_factory()(dag)
            etrace["attempt"] = attempt
            trace["stage"].append({"node": "executor", **etrace})

            feedback = replan_feedback(dag, results, etrace)
            if not feedback or attempt == MAX_REPLANS:
                break

        tables: dict[str, list[dict]] = {}
        citations: list[dict] = []
        plans: list[tuple[str, dict]] = []
        # Nodes that RAN and found nothing. Not failures — the query was valid and the answer
        # was genuinely empty — so they appear in no failure map, and synthesis used to be
        # handed one half of a question with no sign the other half came back empty. The
        # replan above already gets one attempt at fixing it; this is what happens when that
        # attempt does not, and the answer has to say so rather than quietly cover half.
        found_nothing: list[dict] = []
        for node in dag.nodes:
            r = results.get(node.id)
            if r is None:
                continue
            if r["kind"] == "sql":
                tables[node.id] = r["rows"]
                plans.append((node.id, r["plan"].model_dump(mode="json")))
            else:
                citations += r["citations"]
            if not (r.get("rows") if r["kind"] == "sql" else r.get("citations")):
                found_nothing.append({"id": node.id, "kind": node.kind,
                                      "question": node.question})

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
            obs.log("question.done", qid=qid, ok=False, code=first.get("code", "E_NO_ANSWER"),
                    ms=round((time.perf_counter() - started) * 1000, 1),
                    failed_agent=nid, nodes=len(dag.nodes))
            return {"ok": False, "code": first.get("code", "E_NO_ANSWER"),
                    "answer": msg, "failed_agent": nid, "trace": trace}

        # NODE 5 — synthesis. The model chooses what to say; every figure is substituted
        # from executor state, so no number in the answer has passed through a model.
        synth = Synthesizer(Claude(node="synth", trace_id=qid)).run(
            gated.question, tables, citations, etrace["failures"], con=con,
            resolved=resolution.resolved(), found_nothing=found_nothing)
        trace["stage"].append({"node": "synthesizer", **synth["trace"]})

        out = {"ok": True, "answer": synth["answer"], "tables": tables,
               "citations": citations, "plans": plans, "trace": trace,
               "route": "+".join(sorted({n.kind for n in dag.nodes}))}
        # The one line a dashboard would chart: outcome, route, shape and wall time. Token
        # totals stay on the per-call lines rather than being summed here, so a run that dies
        # mid-question still leaves its cost recorded.
        obs.log("question.done", qid=qid, ok=True, route=out["route"],
                ms=round((time.perf_counter() - started) * 1000, 1),
                nodes=len(dag.nodes), tables=len(tables), citations=len(citations),
                replanned=sum(1 for st in trace["stage"] if st.get("node") == "planner") - 1)
        if session and turn is not None:
            session.annotate_answer(turn.ord, _summarise(out))
        return out

    except AgentError as e:
        trace["stage"].append({"node": "error", "code": e.code, "context": e.context})
        # A refusal is an OUTCOME, not a crash: `code` is what distinguishes "we cannot answer
        # that" from "we broke", and charting the two together would hide both.
        obs.log("question.done", qid=qid, ok=False, code=e.code,
                ms=round((time.perf_counter() - started) * 1000, 1))
        return {"ok": False, "code": e.code, "answer": e.message,
                "options": e.context.get("options"), "trace": trace}
    except Exception as e:
        trace["stage"].append({"node": "error", "code": "E_INTERNAL", "detail": str(e)[:300]})
        obs.log("question.done", qid=qid, ok=False, code="E_INTERNAL", error=type(e).__name__,
                ms=round((time.perf_counter() - started) * 1000, 1))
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
