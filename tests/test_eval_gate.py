"""Run the gate eval inside the suite — but only when explicitly asked.

    RUN_LIVE_EVAL=1 pytest tests/test_eval_gate.py -q

The gate's judgement is a model's now, so scoring it costs money and is not deterministic.
That does not belong in a suite whose whole value is being free, offline and repeatable, so
these are skipped by default. They exist so the eval can be wired into CI on a schedule (or
before a prompt change ships) without maintaining a second copy of the case list.

`python -m eval.run_gate -v` is the better way to look at failures; this is the pass/fail
gate around the same cases.
"""
import os

import pytest

from triage.core import db
from triage.serve.gate import Gate
from triage.core.llm import available
from eval.gate_cases import GUARDRAIL_CASES, CONVERSATION_CASES
from eval.run_gate import check_turn, outcome
from triage.serve.session import Session

live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_EVAL") != "1" or not available(),
    reason="live eval: set RUN_LIVE_EVAL=1 and provide ANTHROPIC_API_KEY")

pytestmark = live

# Cases the gate is known to get wrong. Listed rather than deleted so a fix is noticed:
# an entry that starts passing fails `test_known_gap_still_a_gap` and gets promoted.
KNOWN_GAPS: set[str] = set()


@pytest.fixture(scope="module")
def gate():
    from triage.core.llm import Claude
    con = db.connect()
    doc_types = [r[0] for r in con.execute("SELECT DISTINCT doc_type FROM documents")]
    con.close()
    return Gate(Claude(), doc_types=doc_types)


@pytest.mark.parametrize("question,expected,why",
                         [c for c in GUARDRAIL_CASES if c[0] not in KNOWN_GAPS],
                         ids=lambda v: v[:40] if isinstance(v, str) else str(v))
def test_guardrail_case(question, expected, why, gate):
    got, _ = outcome(gate, question)
    assert got == expected, why


@pytest.mark.parametrize("case", CONVERSATION_CASES, ids=lambda c: c["name"])
def test_conversation_case(case, gate):
    """One session per case, so a turn is scored against the history it would really see."""
    sess = Session(path=":memory:")
    failures = []
    try:
        for i, spec in enumerate(case["turns"], 1):
            label, res = outcome(gate, spec["q"], history=sess.history())
            if label == "ok":
                turn = sess.record(spec["q"], res.normalized, res.question, res.mentions)
                if spec.get("answer"):
                    sess.annotate_answer(turn.ord, spec["answer"])
            else:
                sess.record(spec["q"], spec["q"], "", [], blocked=True,
                            block_stage=label.split(":", 1)[-1])
            for name, passed, detail in check_turn(spec, label,
                                                   res if label == "ok" else None):
                if not passed:
                    failures.append(f"turn {i} {name}: {detail}")
    finally:
        sess.close()
    assert not failures, f"{case['why']}\n  " + "\n  ".join(failures)
