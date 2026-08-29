"""Shared scoring machinery for the per-agent evals.

Five agents, five runners, one way of scoring — otherwise each grows its own notion of what
a passing case looks like and the numbers stop being comparable.

Two things this exists to get right:

  * A CHECK IS NOT A CASE. One case usually asserts several things (the right nodes AND the
    right edges AND the right wave count), and reporting "8/10 cases" hides whether the two
    failures were catastrophic or cosmetic. Checks are scored individually and grouped by
    case, so both numbers are visible.

  * AN OUTAGE IS NOT A QUALITY FAILURE. When the API is unreachable — no credit, rate
    limited, network down — every case "fails", and a runner that reports 0% is lying about
    what it measured. `LLMBlocked` stops the run and says so, because the alternative is a
    scoreboard that looks like a broken model instead of a broken key.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field


class LLMBlocked(RuntimeError):
    """The provider refused every request for a reason unrelated to answer quality."""


_BLOCKING = ("credit balance", "insufficient_quota", "authentication_error",
             "invalid x-api-key", "permission_denied", "not_found_error")


def raise_if_blocked(exc: BaseException) -> None:
    """Distinguish "the model is wrong" from "we never reached the model"."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in text for marker in _BLOCKING):
        raise LLMBlocked(str(exc)[:300]) from exc


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CaseResult:
    name: str
    why: str
    checks: list[Check] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return not self.error and all(c.passed for c in self.checks)


@dataclass
class Report:
    agent: str
    cases: list[CaseResult] = field(default_factory=list)

    def add(self, case: CaseResult) -> CaseResult:
        self.cases.append(case)
        return case

    @property
    def checks_passed(self) -> int:
        return sum(1 for c in self.cases for k in c.checks if k.passed)

    @property
    def checks_total(self) -> int:
        return sum(len(c.checks) for c in self.cases)

    @property
    def cases_passed(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    def print(self, verbose: bool = False) -> None:
        for case in self.cases:
            failed = [k for k in case.checks if not k.passed]
            if not verbose and not failed and not case.error:
                continue
            mark = "ok  " if case.passed else "MISS"
            print(f"  {mark} {case.name}")
            if case.error:
                print(f"       ERROR {case.error}")
            for k in (case.checks if verbose else failed):
                flag = "ok " if k.passed else "!! "
                print(f"       {flag}{k.name:<26} {k.detail}")
            if failed or case.error:
                print(f"       ({case.why})")

    def summary_line(self) -> str:
        cp, ct = self.checks_passed, self.checks_total
        pct = 100 * cp / ct if ct else 0.0
        return (f"{self.agent:<14} {cp:>3}/{ct:<4} checks ({pct:>3.0f}%)   "
                f"{self.cases_passed}/{len(self.cases)} cases clean")


def check(name: str, passed: bool, detail: str = "") -> Check:
    return Check(name, bool(passed), detail)


def expect_subset(name: str, want, got) -> Check:
    want, got = set(want or []), set(got or [])
    return check(name, want <= got, f"want⊆ {sorted(want)} got {sorted(got)}")


def expect_equal(name: str, want, got) -> Check:
    return check(name, want == got, f"want {want!r} got {got!r}")


def expect_absent(name: str, forbidden, got) -> Check:
    forbidden, got = set(forbidden or []), set(got or [])
    overlap = forbidden & got
    return check(name, not overlap, f"must omit {sorted(forbidden)}, found {sorted(overlap)}")


def run_report(report: Report, argv: list[str]) -> int:
    verbose = "-v" in argv
    print(report.agent.upper())
    report.print(verbose)
    print()
    print(report.summary_line())
    return 0 if report.cases_passed == len(report.cases) else 1


def guard(fn):
    """Wrap a runner's `main` so an outage is reported as an outage."""
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except LLMBlocked as e:
            print(f"\nBLOCKED — the provider refused every request:\n  {e}\n"
                  f"Nothing was measured. This is not a score of 0.", file=sys.stderr)
            return 2
    return wrapped
