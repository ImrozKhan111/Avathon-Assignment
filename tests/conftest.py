"""Shared fixtures. The whole suite is offline and deterministic — it runs in seconds with no
network and no API key, which is the point: the deterministic core is what makes the system
golden-testable at all.

The database is built from the COMMITTED snapshot in `data/sources/`, never from the live
FDA/SEC APIs. That is the reproducibility boundary — the fetchers are the only step that
touches the network, they run rarely, and their output is version-controlled. A test run can
therefore never be broken by an upstream data change or an outage.
"""
import os

# The suite must not emit thousands of log lines, and must not depend on the developer's
# environment having this set. Done here rather than in each test because `triage.core.obs`
# reads the destination once, at import.
os.environ.setdefault("TRIAGE_LOG", "off")
import os
import pytest

from triage.core import db, retrieval


@pytest.fixture(scope="session", autouse=True)
def _ensure_db():
    if not os.path.exists(db.DB_PATH):
        from data.ingest import main
        main()
    con = db.connect()
    has_fts = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_fts'").fetchone()
    if not has_fts:
        retrieval.build_fts(con)
    con.close()


@pytest.fixture()
def con():
    c = db.connect()
    yield c
    c.close()


@pytest.fixture(scope="session")
def retriever():
    c = db.connect()
    r = retrieval.Retriever(c)
    yield r
    c.close()


def norm_sql(s: str) -> str:
    return " ".join(s.split())


# ---------------------------------------------------------------- the gate's model seam
class FakeGateLLM:
    """Stands in for `triage.core.llm.Claude` so the gate is testable without a key.

    The gate is now a single model call, which means its tests are about the CONTRACT
    around that call — what happens to a refusal, to empty output, to a transport failure,
    and whether the conversation history actually reaches the prompt — not about whether
    Claude reframes well. That second question is a measurement, and it lives in
    `eval/run_gate.py` where it costs money and is allowed to.

    `script` maps a question to the JSON the model would return; `default` covers the rest.
    Every call is recorded so a test can assert on the prompt the gate built.
    """

    def __init__(self, script: dict | None = None, default: dict | None = None,
                 raises: Exception | None = None):
        self.script = script or {}
        self.default = default
        self.raises = raises
        self.calls: list[dict] = []

    @staticmethod
    def question_from(user_prompt: str) -> str:
        _, _, tail = user_prompt.partition("NEW QUESTION\n")
        return tail.strip()

    def json(self, system, user, schema, effort=None):
        self.calls.append({"system": system, "user": user, "schema": schema,
                           "effort": effort})
        if self.raises is not None:
            raise self.raises
        q = self.question_from(user)
        if q in self.script:
            return {**_GATE_OK, **self.script[q]}
        if self.default is not None:
            return {**_GATE_OK, **self.default}
        return {**_GATE_OK, "question": q}


class ScriptedLLM:
    """A model that returns a fixed sequence of responses, for the planner and SQL agent.

    Those two nodes are judged on a different axis from the gate: the planner's output is
    checked by `QueryDAG`'s structural validators and the SQL agent's by four layers ending
    in the compiler, so what the tests need is control over exactly WHAT comes back —
    including the deliberately-invalid responses no real model would reliably produce on
    demand. `responses` is consumed in order; `chat` draws from the same queue, which is
    what lets a test drive the repair round.
    """

    def __init__(self, *responses, raises: Exception | None = None):
        self.responses = list(responses)
        self.raises = raises
        self.calls: list[dict] = []

    def _next(self, kind, system, payload, schema, effort):
        self.calls.append({"kind": kind, "system": system, "payload": payload,
                           "schema": schema, "effort": effort})
        if self.raises is not None:
            raise self.raises
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)

    def json(self, system, user, schema, effort=None):
        return self._next("json", system, user, schema, effort)

    def chat(self, system, turns, schema, effort=None):
        return self._next("chat", system, turns, schema, effort)


_GATE_OK = {
    "blocked": False,
    "block_stage": "",
    "block_reason": "",
    "question": "",
    "mentions": [],
    "rewritten_from_history": False,
    "answers_clarification": False,
    "chosen_option": 0,
    "notes": "",
}


def gate_response(**overrides) -> dict:
    """A complete, schema-shaped gate response with `overrides` applied."""
    return {**_GATE_OK, **overrides}


@pytest.fixture()
def fake_llm():
    return FakeGateLLM()


@pytest.fixture()
def gate(fake_llm):
    from triage.serve.gate import Gate
    return Gate(fake_llm, doc_types=["supply_agreement", "risk_factors"])


@pytest.fixture()
def session(tmp_path):
    from triage.serve.session import Session
    s = Session(path=str(tmp_path / "sessions.db"))
    yield s
    s.close()


def dag_response(nodes, notes="") -> dict:
    """A schema-shaped QueryDAG response. `nodes` is a list of (id, kind, question, deps)."""
    return {"nodes": [{"id": i, "kind": k, "question": q, "depends_on": list(d)}
                      for i, k, q, d in nodes],
            "notes": notes}


def wire_plan(metrics=(), dimensions=(), filters=(), order_by="", descending=True,
              limit=100, notes="", answerable=True, unanswerable_reason="",
              include_unmatched=False, measures=(), grain="") -> dict:
    """A schema-shaped WireQueryPlan response. `filters` is (field, op, [values]).

    Every wire field is required — no pydantic defaults — because the sampler is constrained
    to emit the whole object, and a field with a default is one the model can silently omit.
    So this helper has to grow whenever the schema does, which is the intended friction.
    """
    return {"answerable": answerable, "unanswerable_reason": unanswerable_reason,
            "metrics": list(metrics), "dimensions": list(dimensions),
            "filters": [{"field": f, "op": o, "values": list(v)} for f, o, v in filters],
            "measures": [{"agg": a, "column": c, "distinct": d} for a, c, d in measures],
            "grain": grain,
            "order_by": order_by, "descending": descending, "limit": limit,
            "include_unmatched": include_unmatched, "notes": notes}
