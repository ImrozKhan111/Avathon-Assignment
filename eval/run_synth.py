"""Score answer synthesis. Costs money — it calls the real model.

    python -m eval.run_synth        # summary + failures
    python -m eval.run_synth -v     # every check
"""
from __future__ import annotations
import re
import sys

from triage.core.llm import Claude
from triage.serve.synthesizer import Synthesizer, TABLE_REF, CITE_REF
from eval.harness import CaseResult, Report, check, guard, raise_if_blocked, run_report
from eval.synth_cases import SYNTH_CASES


def score_case(synth: Synthesizer, spec: dict) -> CaseResult:
    case = CaseResult(name=spec["name"], why=spec["why"])
    try:
        out = synth.run(spec["q"], spec["tables"], spec["citations"], spec.get("failures"))
    except Exception as e:
        raise_if_blocked(e)
        case.error = f"{type(e).__name__}: {str(e)[:120]}"
        return case

    trace = out["trace"]
    raw = trace["raw"]["answer"]                 # BEFORE substitution — what the model wrote
    final = out["answer"]

    if "expect_placeholders" in spec:
        refs = set(TABLE_REF.findall(raw))
        want = set(spec["expect_placeholders"])
        case.checks.append(check("uses_placeholder", want <= refs,
                                 f"want {sorted(want)} got {sorted(refs)}"))
    if "forbid_figures" in spec:
        # Strip the placeholders first, or a node id containing a digit would false-positive.
        prose = TABLE_REF.sub("", raw)
        leaked = [f for f in spec["forbid_figures"] if re.search(rf"\b{re.escape(f)}\b", prose)]
        case.checks.append(check("no_figures_retyped", not leaked, f"leaked {leaked}"))
    if spec.get("expect_no_invented_citations"):
        case.checks.append(check("grounded_citations",
                                 not trace["hallucinated_citations"],
                                 f"invented {trace['hallucinated_citations']}"))
    if "must_mention" in spec:
        low = final.lower()
        missing = [m for m in spec["must_mention"] if m.lower() not in low]
        case.checks.append(check("admits_gap", not missing, f"missing {missing}"))

    case.checks.append(check("no_unknown_tables", not trace["unknown_tables"],
                             f"{trace['unknown_tables']}"))
    case.checks.append(check("every_table_reaches_the_reader",
                             not (set(spec["tables"]) - set(trace["tables_inserted"])
                                  - set(trace["appended_unreferenced"])),
                             f"inserted {trace['tables_inserted']} "
                             f"appended {trace['appended_unreferenced']}"))
    case.checks.append(check("answer_not_empty", bool(final.strip()), f"{len(final)} chars"))
    return case


@guard
def main() -> int:
    synth = Synthesizer(Claude(node="synth"))
    report = Report("synthesizer")
    for spec in SYNTH_CASES:
        report.add(score_case(synth, spec))
    return run_report(report, sys.argv)


if __name__ == "__main__":
    sys.exit(main())
