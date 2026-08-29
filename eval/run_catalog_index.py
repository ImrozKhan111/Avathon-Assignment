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

from triage import catalog, catalog_index
from triage.catalog_index import CatalogueIndex, render
from eval.catalog_index_cases import CATALOG_INDEX_CASES
from eval.harness import CaseResult, Report, check, guard, run_report


def build_index(top_metrics: int | None = None) -> CatalogueIndex:
    idx = CatalogueIndex()
    idx.stuff_below = 0                      # force slicing; today's catalogue would stuff
    if top_metrics is not None:
        catalog_index.TOP_METRICS = top_metrics
    return idx


def score_case(idx: CatalogueIndex, question, gold_metrics, gold_grain, why) -> CaseResult:
    case = CaseResult(name=question[:56], why=why)
    sl = idx.select(question)
    got = set(sl.metrics)
    case.checks.append(check("metric_recall", bool(gold_metrics & got),
                             f"want any of {sorted(gold_metrics)} got {sorted(got)}"))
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
