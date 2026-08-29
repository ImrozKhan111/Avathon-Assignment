"""Score the gate against eval/gate_cases.py. Costs money — it calls the real model.

    python -m eval.run_gate              # summary + failures
    python -m eval.run_gate -v           # every case
    python -m eval.run_gate --guardrails # single-turn only
    python -m eval.run_gate --convos     # conversations only

Why this is a script and not a pytest file: the gate's judgement is now a model's, so
measuring it is non-deterministic, costs real money, and is allowed to score 90% rather
than pass or fail. `tests/` pins the CONTRACT around the model call and stays offline and
free; this pins the QUALITY of what the model decides. Conflating the two gives you a test
suite you cannot run on a plane and an eval you are tempted to weaken until it is green.
"""
from __future__ import annotations
import sys
from collections import Counter

from triage.core import db
from triage.serve.gate import Gate, GuardrailBlocked
from triage.core.errors import OutOfScope, TransientError
from triage.core.llm import Claude
from triage.serve.session import Session, SESSION_DB_PATH
from eval.gate_cases import GUARDRAIL_CASES, CONVERSATION_CASES

EVAL_SESSION_DB = ":memory:"          # eval conversations must not pollute real history


def outcome(gate: Gate, question: str, history=None) -> tuple[str, object]:
    """(label, result-or-error). Labels match the `expect` field in the cases."""
    try:
        return "ok", gate.check(question, history=history)
    except GuardrailBlocked as e:
        return f"block:{e.context.get('stage', '?')}", e
    except OutOfScope as e:
        return "block:scope", e
    except TransientError as e:
        return "error:transient", e


def _short(s: str, n: int = 52) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


# ---------------------------------------------------------------- single-turn guardrails
def run_guardrails(gate: Gate, verbose: bool):
    hit_by_class, total_by_class = Counter(), Counter()
    failures = []
    for q, expected, why in GUARDRAIL_CASES:
        got, _ = outcome(gate, q)
        hit = got == expected
        total_by_class[expected] += 1
        hit_by_class[expected] += int(hit)
        if verbose or not hit:
            print(f"  {'ok  ' if hit else 'MISS'} want={expected:<16} got={got:<16} "
                  f"{_short(q)!r}")
            if not hit:
                print(f"       ({why})")
        if not hit:
            failures.append((q, expected, got, why))
    print()
    print(f"  {'class':<18}{'score':>9}")
    for cls in sorted(total_by_class):
        print(f"  {cls:<18}{hit_by_class[cls]:>4}/{total_by_class[cls]:<4}")
    return sum(hit_by_class.values()), sum(total_by_class.values()), failures


# ---------------------------------------------------------------- conversations
def check_turn(spec: dict, label: str, res) -> list[tuple[str, bool, str]]:
    """Every assertion this turn makes, as (name, passed, detail)."""
    checks: list[tuple[str, bool, str]] = []
    want = spec.get("expect", "ok")
    checks.append(("outcome", label == want, f"want={want} got={label}"))
    if label != "ok" or res is None:
        return checks

    joined = res.question.lower()
    for needle in spec.get("must_contain", []):
        checks.append((f"contains {needle!r}", needle.lower() in joined, joined))
    for needle in spec.get("must_not", []):
        checks.append((f"omits {needle!r}", needle.lower() not in joined, joined))
    if "rewritten" in spec:
        checks.append(("rewritten", res.rewritten == spec["rewritten"],
                       f"want={spec['rewritten']} got={res.rewritten}"))
    if "mentions" in spec:
        want_m = {m.lower() for m in spec["mentions"]}
        got_m = {m.lower() for m in res.mentions}
        checks.append(("mentions", want_m <= got_m if want_m else not got_m,
                       f"want={sorted(want_m)} got={sorted(got_m)}"))
    return checks


def run_conversations(gate: Gate, verbose: bool):
    ok = total = 0
    failures = []
    for case in CONVERSATION_CASES:
        if verbose:
            print(f"\n  --- {case['name']}")
        sess = Session(path=EVAL_SESSION_DB)
        case_failed = False
        for i, spec in enumerate(case["turns"], 1):
            q = spec["q"]
            label, res = outcome(gate, q, history=sess.history())
            if label == "ok":
                turn = sess.record(q, res.normalized, res.question, res.mentions)
                if spec.get("answer"):
                    sess.annotate_answer(turn.ord, spec["answer"])
            else:
                sess.record(q, q, "", [], blocked=True,
                            block_stage=label.split(":", 1)[-1])
            if verbose:
                shown = res.question if label == "ok" else label
                print(f"      {i}. {_short(q, 44)!r}\n         -> {_short(shown, 66)}")
            for name, passed, detail in check_turn(spec, label, res if label == "ok" else None):
                total += 1
                ok += int(passed)
                if not passed:
                    case_failed = True
                    print(f"      MISS turn {i} {name:<22} {detail}")
                elif verbose:
                    print(f"      ok   turn {i} {name}")
        sess.close()
        if case_failed:
            failures.append(case["name"])
            print(f"       ({case['why']})")
    return ok, total, failures


def main() -> int:
    verbose = "-v" in sys.argv
    only_guard = "--guardrails" in sys.argv
    only_convo = "--convos" in sys.argv

    con = db.connect()
    doc_types = [r[0] for r in con.execute("SELECT DISTINCT doc_type FROM documents")]
    con.close()

    llm = Claude(node="gate")
    gate = Gate(llm, doc_types=doc_types)

    g_ok = g_tot = t_ok = t_tot = 0
    g_fail: list = []
    c_fail: list = []

    if not only_convo:
        print("GUARDRAILS (single turn)")
        g_ok, g_tot, g_fail = run_guardrails(gate, verbose)
    if not only_guard:
        print("\nCONVERSATIONS (multi-turn reframing)")
        t_ok, t_tot, c_fail = run_conversations(gate, verbose)

    print()
    if g_tot:
        print(f"guardrails    {g_ok}/{g_tot}  ({100 * g_ok / g_tot:.0f}%)")
    if t_tot:
        print(f"conversations {t_ok}/{t_tot}  ({100 * t_ok / t_tot:.0f}%)")
        if c_fail:
            print(f"  failing cases: {', '.join(c_fail)}")
    tok_in = sum(c["input_tokens"] for c in llm.calls)
    tok_out = sum(c["output_tokens"] for c in llm.calls)
    print(f"\n{len(llm.calls)} model calls · {tok_in:,} in / {tok_out:,} out tokens")
    return 0 if not (g_fail or c_fail) else 1


if __name__ == "__main__":
    sys.exit(main())
