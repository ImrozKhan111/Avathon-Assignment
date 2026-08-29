"""Score the SQL query plan generator. Costs money — it calls the real model.

    python -m eval.run_sql        # summary + failures
    python -m eval.run_sql -v     # every check
"""
from __future__ import annotations
import sys

from triage.core import db
from triage.core.errors import CapabilityGap, MalformedPlanError, SemanticError
from triage.core.llm import Claude
from triage.serve.sql_agent import SQLAgent
from eval.harness import (CaseResult, Report, check, expect_absent, expect_subset, guard,
                          raise_if_blocked, run_report)
from eval.sql_cases import SQL_CASES


def score_case(agent: SQLAgent, con, spec: dict) -> CaseResult:
    case = CaseResult(name=spec["name"], why=spec["why"])
    declined = False
    rejected_by = None
    out = None
    try:
        out = agent.run(spec["q"], con, resolved=spec.get("resolved"))
    except CapabilityGap as e:
        declined, rejected_by = True, e.code
    except (SemanticError, MalformedPlanError) as e:
        rejected_by = e.code
    except Exception as e:
        raise_if_blocked(e)
        case.error = f"{type(e).__name__}: {str(e)[:120]}"
        return case

    if "answerable" in spec:
        # Declining and being refused by a semantic check are both honest outcomes; the one
        # that must never happen is a compiled number for an unanswerable question.
        got_answerable = out is not None
        case.checks.append(check("answerable", got_answerable == spec["answerable"],
                                 f"want {spec['answerable']} got {got_answerable}"
                                 f"{' via ' + rejected_by if rejected_by else ''}"))
    if "compiles" in spec:
        case.checks.append(check("compiles", (out is not None) == spec["compiles"],
                                 f"want {spec['compiles']} got {out is not None}"
                                 f"{' (' + rejected_by + ')' if rejected_by else ''}"))

    if out is None:
        return case

    plan = out["plan"]
    # A measure is scored by what it AGGREGATES, not by the alias the compiler derives:
    # count(recalls.recall_number) and count(recalls.recall_number) reached two different
    # ways are the same answer, and pinning the alias would test the compiler, not the model.
    metrics = set(plan.metric_strs())
    measures = {f"{m.agg}:{m.column or 'rows'}{':distinct' if m.distinct else ''}"
                for m in plan.measures}
    dims = set(plan.dimensions)
    fields = {f.field for f in plan.filters}

    if "measures" in spec:
        case.checks.append(expect_subset("measures", spec["measures"], measures))
    if "measures_any" in spec:
        hit = set(spec["measures_any"]) & measures
        case.checks.append(check("measures_any", bool(hit),
                                 f"want any of {sorted(spec['measures_any'])} got {sorted(measures)}"))
    if "grain" in spec:
        case.checks.append(check("grain", plan.grain == spec["grain"],
                                 f"want {spec['grain']!r} got {plan.grain!r}"))
    if "include_unmatched" in spec:
        case.checks.append(check("include_unmatched",
                                 plan.include_unmatched == spec["include_unmatched"],
                                 f"want {spec['include_unmatched']} got {plan.include_unmatched}"))

    if "metrics" in spec:
        case.checks.append(expect_subset("metrics", spec["metrics"], metrics))
    if "metrics_any" in spec:
        hit = set(spec["metrics_any"]) & metrics
        case.checks.append(check("metrics_any", bool(hit),
                                 f"want any of {sorted(spec['metrics_any'])} "
                                 f"got {sorted(metrics)}"))
    if "not_metrics" in spec:
        case.checks.append(expect_absent("not_metrics", spec["not_metrics"], metrics))
    if "dimensions" in spec:
        case.checks.append(expect_subset("dimensions", spec["dimensions"], dims))
    if "not_dimensions" in spec:
        case.checks.append(expect_absent("not_dimensions", spec["not_dimensions"], dims))
    if "min_limit" in spec:
        case.checks.append(check("min_limit", plan.limit >= spec["min_limit"],
                                 f">= {spec['min_limit']}, got {plan.limit}"))
    if spec.get("no_dimensions"):
        case.checks.append(check("no_dimensions", not dims, f"got {sorted(dims)}"))
    if "filter_fields" in spec:
        case.checks.append(expect_subset("filter_fields", spec["filter_fields"], fields))
    if "not_filter_fields" in spec:
        case.checks.append(expect_absent("not_filter_fields", spec["not_filter_fields"], fields))
    if "max_repairs" in spec:
        r = out["trace"]["repairs"]
        case.checks.append(check("repairs", r <= spec["max_repairs"],
                                 f"<= {spec['max_repairs']}, got {r}"))
    case.checks.append(check("rows_returned", out["trace"]["row_count"] >= 0,
                             f"{out['trace']['row_count']} rows"))
    return case


@guard
def main() -> int:
    con = db.connect()
    try:
        agent = SQLAgent(Claude(node="sql"))
        report = Report("sql_agent")
        for spec in SQL_CASES:
            report.add(score_case(agent, con, spec))
        return run_report(report, sys.argv)
    finally:
        con.close()


if __name__ == "__main__":
    sys.exit(main())
