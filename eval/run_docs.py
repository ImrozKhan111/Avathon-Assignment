"""Score the document executor. Free and deterministic — no model, no key, no network.

    python -m eval.run_docs        # summary + failures
    python -m eval.run_docs -v     # every check
"""
from __future__ import annotations
import sys

from triage.core import db, retrieval
from triage.serve.docs_agent import DocsAgent, _identifying
from eval.docs_cases import DOCS_CASES
from eval.harness import CaseResult, Report, check, expect_subset, guard, run_report


def score_case(agent: DocsAgent, spec: dict) -> CaseResult:
    case = CaseResult(name=spec["name"], why=spec["why"])
    out = agent.run(spec["q"], registrants=spec.get("registrants"), k=spec.get("k", 5))
    hits = out["citations"]
    types = {h["doc_type"] for h in hits}
    docs = {h["doc_id"] for h in hits}

    if spec.get("expect_empty"):
        case.checks.append(check("empty", not hits,
                                 f"{len(hits)} hits: {sorted(docs)[:3]}"))
        return case

    case.checks.append(check("returned_something", bool(hits), f"{len(hits)} hits"))
    if "expect_doc_types" in spec:
        case.checks.append(expect_subset("doc_types", spec["expect_doc_types"] & types
                                         or spec["expect_doc_types"], types)
                           if spec["expect_doc_types"] & types
                           else check("doc_types", False,
                                      f"want one of {sorted(spec['expect_doc_types'])} "
                                      f"got {sorted(types)}"))
    if "expect_doc" in spec:
        case.checks.append(check("expect_doc", spec["expect_doc"] in docs,
                                 f"{spec['expect_doc']} in {sorted(docs)}"))
    if "expect_any_doc" in spec:
        hit = set(spec["expect_any_doc"]) & docs
        case.checks.append(check("expect_any_doc", bool(hit),
                                 f"want any of {spec['expect_any_doc']} got {sorted(docs)}"))
    if "expect_only" in spec:
        wanted = set()
        for token in spec["expect_only"]:
            wanted |= _identifying(token)
        strays = [h["registrant"] for h in hits
                  if not (_identifying(h.get("registrant") or "") & wanted)]
        case.checks.append(check("scoped", not strays,
                                 f"off-scope: {[s[:24] for s in strays[:3]]}"))
    return case


@guard
def main() -> int:
    con = db.connect(check_same_thread=False)
    try:
        agent = DocsAgent(retrieval.Retriever(con), k=5)
        report = Report("docs_agent")
        for spec in DOCS_CASES:
            report.add(score_case(agent, spec))
        return run_report(report, sys.argv)
    finally:
        con.close()


if __name__ == "__main__":
    sys.exit(main())
