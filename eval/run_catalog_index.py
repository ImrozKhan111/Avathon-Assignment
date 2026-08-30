"""Score retrieval over the semantic layer. Free and deterministic — no model, no key.

    python -m eval.run_catalog_index          # summary + failures
    python -m eval.run_catalog_index -v       # every check
    python -m eval.run_catalog_index --sweep  # recall vs how much the slice keeps

RECALL is the number that matters. A slice missing the needed metric turns an answerable
question into a refusal, and unlike a wrong plan there is nothing downstream that can
recover it. The sweep exists because the temptation is to shrink the slice for tokens, and
this shows what that costs.
"""
from __future__ import annotations
import sys

from triage.core import catalog
from triage.serve import catalog_index
from triage.serve.catalog_index import CatalogueIndex, render
from eval.catalog_index_cases import CATALOG_INDEX_CASES, PARAPHRASE_CASES
from eval.harness import CaseResult, Report, check, guard, run_report


def build_index(top_metrics: int | None = None) -> CatalogueIndex:
    idx = CatalogueIndex()
    idx.stuff_below = 0                      # force slicing; today's catalogue would stuff
    if top_metrics is not None:
        catalog_index.TOP_METRICS = top_metrics
    return idx


def score_case(idx: CatalogueIndex, question, gold, gold_grain, why) -> CaseResult:
    """`gold` holds what the slice must reach for the question to stay answerable: declared
    metric names, and — since most measures are now composed at runtime rather than named —
    qualified `table.column` names the plan would aggregate. A question is satisfied by ANY
    of them, because a count of firms and a distinct count of firm ids answer the same ask.
    """
    case = CaseResult(name=question[:56], why=why)
    sl = idx.select(question)
    reachable = set(sl.metrics) | set(sl.measure_columns)
    case.checks.append(check("metric_recall", bool(gold & reachable),
                             f"want any of {sorted(gold)} got metrics {sorted(sl.metrics)}"
                             f" + {len(sl.measure_columns)} measure columns"))
    if gold_grain:
        case.checks.append(check("grain", sl.grain == gold_grain,
                                 f"want {gold_grain} got {sl.grain}"))
    case.checks.append(check("firm_id_pinned", "firm_id" in sl.filters,
                             f"filters {sl.filters[:6]}"))
    # A slice is only useful if it is smaller than the thing it replaces.
    case.checks.append(check("smaller_than_full",
                             len(render(sl)) < len(render(idx.full_slice())),
                             f"{len(render(sl))} vs {len(render(idx.full_slice()))} chars"))
    return case


@guard
def main() -> int:
    idx = build_index()
    report = Report("catalog_index")
    for question, gold, grain, why in CATALOG_INDEX_CASES:
        report.add(score_case(idx, question, gold, grain, why))
    rc = run_report(report, sys.argv)

    # Reach: can the slice find a column the question only DESCRIBES? This is the number the
    # build-time profile exists to move, so it is reported next to recall rather than buried.
    # "Describes" rather than "never names": six of the seven share no token with the column
    # they need, but "which recalls are still open" does share one with `recall_status`, and
    # a claim that has to be qualified is better written qualified.
    reached = sum(1 for q, want in PARAPHRASE_CASES
                  if want in (sl := idx.select(q)).dimensions or want in sl.filters)
    print(f"paraphrase    {reached}/{len(PARAPHRASE_CASES)} columns reached by questions that "
          f"describe them rather than name them")

    full = len(render(idx.full_slice()))
    avg = sum(len(render(idx.select(q))) for q, *_ in CATALOG_INDEX_CASES) / len(CATALOG_INDEX_CASES)
    print(f"\nprompt size   full {full:,} chars   sliced {avg:,.0f} avg "
          f"({100 * avg / full:.0f}%)")

    if "--sweep" in sys.argv:
        print("\nTOP_METRICS sweep — what shrinking the slice costs in recall")
        original = catalog_index.TOP_METRICS
        try:
            for k in (1, 2, 3, 5, 8, 12, 20):
                idx2 = build_index(top_metrics=k)
                hits = sum(1 for q, gold, _g, _w in CATALOG_INDEX_CASES
                           if gold & set(idx2.select(q).metrics))
                size = sum(len(render(idx2.select(q))) for q, *_ in CATALOG_INDEX_CASES) / len(CATALOG_INDEX_CASES)
                print(f"  top {k:>2}   recall {hits:>2}/{len(CATALOG_INDEX_CASES)}   "
                      f"{size:>6,.0f} chars avg")
        finally:
            catalog_index.TOP_METRICS = original
    return rc


if __name__ == "__main__":
    sys.exit(main())
