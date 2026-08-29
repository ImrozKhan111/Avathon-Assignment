"""Score the planner. Costs money — it calls the real model.

    python -m eval.run_planner        # summary + failures
    python -m eval.run_planner -v     # every check
"""
from __future__ import annotations
import sys

from triage.core.llm import Claude
from triage.serve.planner import Planner
from eval.harness import (CaseResult, Report, check, expect_absent, expect_equal,
                          expect_subset, guard, raise_if_blocked, run_report)
from eval.planner_cases import PLANNER_CASES


def score_case(planner: Planner, spec: dict) -> CaseResult:
    case = CaseResult(name=spec["name"], why=spec["why"])
    try:
        dag, trace = planner.plan(spec["q"], spec.get("mentions", []))
    except Exception as e:
        raise_if_blocked(e)
        case.error = f"{type(e).__name__}: {str(e)[:120]}"
        return case

    kinds = {n.kind for n in dag.nodes}
    waves = dag.levels()
    has_edge = any(n.depends_on for n in dag.nodes)

    if "kinds" in spec:
        case.checks.append(expect_subset("kinds", spec["kinds"], kinds))
    if "not_kinds" in spec:
        case.checks.append(expect_absent("not_kinds", spec["not_kinds"], kinds))
    if "n_nodes" in spec:
        case.checks.append(expect_equal("n_nodes", spec["n_nodes"], len(dag.nodes)))
    if "max_nodes" in spec:
        case.checks.append(check("max_nodes", len(dag.nodes) <= spec["max_nodes"],
                                 f"<= {spec['max_nodes']}, got {len(dag.nodes)}"))
    if "waves" in spec:
        case.checks.append(expect_equal("waves", spec["waves"], len(waves)))
    if "has_edge" in spec:
        case.checks.append(expect_equal("has_edge", spec["has_edge"], has_edge))
    case.checks.append(check("plan_shape",
                             bool(dag.nodes),
                             f"{[(n.id, n.kind, n.depends_on) for n in dag.nodes]}"))
    return case


@guard
def main() -> int:
    planner = Planner(Claude(node="planner"))
    report = Report("planner")
    for spec in PLANNER_CASES:
        report.add(score_case(planner, spec))
    return run_report(report, sys.argv)


if __name__ == "__main__":
    sys.exit(main())
