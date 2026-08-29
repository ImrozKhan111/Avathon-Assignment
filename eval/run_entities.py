"""Score the entity linker. Free and deterministic — no model, no key, no network.

    python -m eval.run_entities        # summary + failures
    python -m eval.run_entities -v     # every case
    python -m eval.run_entities --sweep  # how MIN_CONFIDENCE would score at other values

The sweep is the point of separating this from the unit tests: `MIN_CONFIDENCE` is the only
tuned number in the linker, and printing how the case set scores across a range is what
turns it from a chosen constant into a measured one.
"""
from __future__ import annotations
import sys
from collections import Counter

from triage.core import db
from triage.core import linker
from eval.entity_cases import ENTITY_CASES


def score_cases(con, verbose: bool = False, min_confidence: float | None = None):
    original = linker.MIN_CONFIDENCE
    if min_confidence is not None:
        linker.MIN_CONFIDENCE = min_confidence
    hit_by, total_by = Counter(), Counter()
    failures = []
    try:
        for surface, expected, expected_id, why in ENTITY_CASES:
            res = linker.resolve(con, [surface])
            if expected == "skip":
                got = "skip" if not res.mentions else "resolved-anyway"
                ok = got == "skip"
                got_id = None
            else:
                m = res.mentions[0]
                got, got_id = m.status, (m.best.firm_id if m.best else None)
                ok = got == expected and (expected_id is None or got_id == expected_id)
            total_by[expected] += 1
            hit_by[expected] += int(ok)
            # The decision that actually matters: proceed, or stop and ask. A mention that
            # is `low_confidence` when we expected `unmatched` still asks the user, and the
            # user never sees the difference. Scored separately so a label quibble cannot
            # masquerade as a behavioural failure.
            if expected != "skip":
                want_ask, got_ask = expected != "resolved", got != "resolved"
                total_by["ASKS-USER"] += 1
                hit_by["ASKS-USER"] += int(want_ask == got_ask)
            if verbose or not ok:
                print(f"  {'ok  ' if ok else 'MISS'} {surface!r:<24} want={expected:<15}"
                      f" got={got:<15} {got_id or ''}")
                if not ok:
                    print(f"       ({why})")
            if not ok:
                failures.append((surface, expected, got, why))
    finally:
        linker.MIN_CONFIDENCE = original
    return hit_by, total_by, failures


def main() -> int:
    verbose = "-v" in sys.argv
    con = db.connect()
    try:
        print("ENTITY LINKER")
        hit_by, total_by, failures = score_cases(con, verbose)
        print()
        print(f"  {'status':<18}{'score':>9}")
        for cls in sorted(total_by):
            print(f"  {cls:<18}{hit_by[cls]:>4}/{total_by[cls]:<4}")
        ok, tot = sum(hit_by.values()), sum(total_by.values())
        print(f"\nlinker  {ok}/{tot}  ({100 * ok / tot:.0f}%)  "
              f"at MIN_CONFIDENCE={linker.MIN_CONFIDENCE}")

        if "--sweep" in sys.argv:
            print("\nEXTRA_CONTEXT_WEIGHT sweep — how much an unmatched mention token counts")
            print("when the firm's own tokens were all matched")
            original_w = linker.EXTRA_CONTEXT_WEIGHT
            try:
                for w in (0.0, 0.25, 0.5, 0.65, 0.8, 1.0):
                    linker.EXTRA_CONTEXT_WEIGHT = w
                    h, t, _ = score_cases(con, False)
                    print(f"  {w:>4}   {sum(h.values()):>2}/{sum(t.values())}")
            finally:
                linker.EXTRA_CONTEXT_WEIGHT = original_w

            print("\nMIN_CONFIDENCE sweep — the constant, measured rather than chosen")
            for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                h, t, _ = score_cases(con, False, min_confidence=v)
                print(f"  {v:>4}   {sum(h.values()):>2}/{sum(t.values())}")
    finally:
        con.close()
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
