#!/usr/bin/env python3
"""Ask a structured question; get rows + the plan + a JSON trace. No API key needed.

    python cli.py "on-time rate by supplier, worst first"
    python cli.py "total spend by material in 2025-Q2" --json
    python cli.py "should we dual-source Kraylon"          # routed to contract/hybrid (stub)

This drives the DETERMINISTIC path end-to-end: question → QueryPlan (rule planner) → semantic
checks → compiled SQL → rows → answer. Every failure returns a typed error with a user message
and a forensic trace — the two-audience split the write-up argues for.
"""
from __future__ import annotations
import sys
import json

from triage import compiler, db
from triage.planner_rules import plan_from_text
from triage.errors import AgentError


def answer(question: str) -> dict:
    trace = {"question": question, "stage": [], "route": "structured"}
    con = db.connect()
    try:
        # guardrail
        if not question.strip():
            return {"ok": False, "code": "E_EMPTY", "answer": "Ask a question.", "trace": trace}

        # NL → typed plan (the LLM planner fills the same object)
        plan, ptrace = plan_from_text(question, con)
        trace["stage"].append({"node": "planner", **ptrace})

        # compile (runs join-path + fan-out + filter-type checks) → SQL
        sql, params, meta = compiler.compile(plan)
        trace["stage"].append({"node": "compiler", "sql": sql, "params": params, "meta": meta})

        # dry-run then execute
        db.explain(sql, params, con)                         # layer 4: fail loudly if it won't run
        rows = db.run(sql, params, con)
        trace["stage"].append({"node": "execute", "row_count": len(rows)})

        return {"ok": True, "answer": rows, "plan": plan.model_dump(mode="json"),
                "sql": sql, "trace": trace}

    except AgentError as e:                                   # typed, user-facing failure
        trace["stage"].append({"node": "error", "code": e.code, "context": e.context})
        return {"ok": False, "code": e.code, "answer": e.message, "trace": trace}
    except Exception as e:                                    # e.g. Pydantic ValidationError
        code = "E_PLAN_MALFORMED" if e.__class__.__name__ == "ValidationError" else "E_INTERNAL"
        trace["stage"].append({"node": "error", "code": code, "detail": str(e)[:300]})
        return {"ok": False, "code": code, "answer": str(e).splitlines()[0], "trace": trace}
    finally:
        con.close()


def _fmt_rows(rows: list[dict]) -> str:
    if not rows:
        return "  (no rows)"
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(_cell(r[c])) for r in rows)) for c in cols}
    head = "  " + "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  " + "  ".join("-" * widths[c] for c in cols)
    body = ["  " + "  ".join(_cell(r[c]).ljust(widths[c]) for c in cols) for r in rows[:20]]
    return "\n".join([head, sep, *body])


def _cell(v) -> str:
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    show_json = "--json" in argv
    question = " ".join(a for a in argv[1:] if a != "--json")
    res = answer(question)

    if res["ok"]:
        print(f"Q: {question}\n")
        print(_fmt_rows(res["answer"]))
        print(f"\nplan: {json.dumps(res['plan'])}")
    else:
        print(f"Q: {question}\n\n  [{res['code']}] {res['answer']}")
    if show_json:
        print("\n--- trace ---")
        print(json.dumps(res["trace"], indent=2, default=str))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
