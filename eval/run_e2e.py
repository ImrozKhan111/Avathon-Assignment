"""Score the whole pipeline, end to end, across turns. Costs money — several calls per turn.

    python -m eval.run_e2e        # summary + failures
    python -m eval.run_e2e -v     # every check

Per-agent evals ask whether each node does its job. This asks whether the HANDOFFS hold,
which is where a five-agent pipeline actually breaks: every node can score well alone while
the system still answers the wrong question.
"""
from __future__ import annotations
import sys

from cli import answer
from triage.serve.session import Session
from eval.e2e_cases import E2E_CASES
from eval.harness import (CaseResult, Report, check, expect_equal, guard, raise_if_blocked,
                          run_report)

EVAL_SESSION_DB = ":memory:"      # scoring must never write into real conversation history


def _stages(res: dict) -> dict:
    return {s["node"]: s for s in res.get("trace", {}).get("stage", [])}


def score_turn(case: CaseResult, i: int, spec: dict, res: dict) -> None:
    tag = f"t{i}"
    ok = bool(res.get("ok"))
    case.checks.append(expect_equal(f"{tag}.ok", spec["expect_ok"], ok))
    if "expect_code" in spec:
        case.checks.append(expect_equal(f"{tag}.code", spec["expect_code"], res.get("code")))
    if "clarify_agent" in spec:
        st = _stages(res)
        # The clarification's agent is echoed onto the error context by the CLI.
        case.checks.append(check(f"{tag}.clarify_agent",
                                 res.get("code") == "E_CLARIFY",
                                 f"code={res.get('code')} linker={st.get('linker') is not None}"))
    if not ok:
        return

    st = _stages(res)
    if "route" in spec:
        case.checks.append(expect_equal(f"{tag}.route", spec["route"], res.get("route")))
    if "waves" in spec:
        got = len(st.get("executor", {}).get("waves", []))
        case.checks.append(expect_equal(f"{tag}.waves", spec["waves"], got))
    if "min_rows" in spec:
        total = sum(len(r) for r in (res.get("tables") or {}).values())
        case.checks.append(check(f"{tag}.min_rows", total >= spec["min_rows"],
                                 f">= {spec['min_rows']}, got {total}"))
    if "has_citations" in spec:
        case.checks.append(expect_equal(f"{tag}.has_citations", spec["has_citations"],
                                        bool(res.get("citations"))))
    text = (res.get("answer") or "").lower()
    for needle in spec.get("answer_has", []):
        case.checks.append(check(f"{tag}.has {needle!r}", needle.lower() in text,
                                 f"not in answer ({len(text)} chars)"))
    for needle in spec.get("answer_lacks", []):
        case.checks.append(check(f"{tag}.lacks {needle!r}", needle.lower() not in text,
                                 "leaked into the answer"))


def score_case(spec: dict) -> CaseResult:
    case = CaseResult(name=spec["name"], why=spec["why"])
    sess = Session(path=EVAL_SESSION_DB)
    try:
        for i, turn in enumerate(spec["turns"], 1):
            try:
                res = answer(turn["q"], session=sess)
            except Exception as e:                      # answer() catches AgentError itself
                raise_if_blocked(e)
                case.error = f"turn {i}: {type(e).__name__}: {str(e)[:120]}"
                return case
            if res.get("code") == "E_TRANSIENT":
                raise_if_blocked(RuntimeError(
                    str(_stages(res).get("error", {}).get("context", {}))))
            score_turn(case, i, turn, res)
    finally:
        sess.close()
    return case


@guard
def main() -> int:
    report = Report("end-to-end")
    for spec in E2E_CASES:
        report.add(score_case(spec))
    return run_report(report, sys.argv)


if __name__ == "__main__":
    sys.exit(main())
