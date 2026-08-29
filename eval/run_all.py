"""Every eval, one summary table.

    python -m eval.run_all            # all of them
    python -m eval.run_all --free     # only the ones that cost nothing
    python -m eval.run_all -v         # every check of every agent

    TRIAGE_MODEL=claude-sonnet-5 python -m eval.run_all   # same suite, different model

Three of the eight cost nothing — the entity linker, the document executor and catalogue
retrieval are deterministic, so they run offline and belong in CI. The rest call the model,
and the last one calls it several times per turn.
"""
from __future__ import annotations
import sys

from triage.core.llm import model_name
from eval.harness import LLMBlocked

FREE = [("entities", "eval.run_entities"), ("docs", "eval.run_docs"),
        ("catalog", "eval.run_catalog_index")]
PAID = [("gate", "eval.run_gate"), ("planner", "eval.run_planner"),
        ("sql", "eval.run_sql"), ("synth", "eval.run_synth"), ("e2e", "eval.run_e2e")]


def main() -> int:
    import importlib
    only_free = "--free" in sys.argv
    suites = FREE + ([] if only_free else PAID)
    # Print the model per node, not one global name: the configuration is mixed on purpose
    # (see triage/llm.py NODE_MODELS) and a single line would hide that.
    print("models:")
    for node in ("gate", "planner", "sql", "synth"):
        print(f"  {node:<10}{model_name(node)}")
    print(f"suites: {', '.join(n for n, _ in suites)}\n")

    results: list[tuple[str, int]] = []
    for name, mod in suites:
        print("=" * 74)
        try:
            rc = importlib.import_module(mod).main()
        except LLMBlocked as e:
            print(f"BLOCKED: {e}")
            rc = 2
        except SystemExit as e:                       # run_gate calls sys.exit
            rc = int(e.code or 0)
        results.append((name, rc))
        print()

    print("=" * 74)
    print(f"{'suite':<12}{'result':>10}")
    for name, rc in results:
        label = {0: "pass", 1: "FAIL", 2: "blocked"}.get(rc, f"rc={rc}")
        print(f"  {name:<12}{label:>8}")
    return 0 if all(rc == 0 for _n, rc in results) else 1


if __name__ == "__main__":
    sys.exit(main())
