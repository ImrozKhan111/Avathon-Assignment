"""Typed error taxonomy — retryability is a PROPERTY OF THE CLASS, not a string match.

String-matching error text is fragile: a reworded upstream message silently changes retry
behaviour. Here the recovery policy is encoded in the type, and the four validation layers map
to four distinct recoveries:

  1 Syntactic   — not JSON at all            → retry same prompt          (TransientError-ish)
  2 Schematic   — Pydantic field/type/shape  → retry with the error fed back (MalformedPlanError)
  3 Semantic    — invented metric / no join  → re-plan elsewhere, don't retry (SemanticError)
  4 Executable  — compiles but won't run      → structural bug, fail loudly

Governance denials and empty results are TERMINAL — a correct answer must never be retried
around. Bounds nest (retries × re-plans × supervisor rounds), so every loop needs a bound that
does not depend on another bound holding, plus a global budget that trips regardless.
"""
from __future__ import annotations


class AgentError(Exception):
    retryable = False           # retry the SAME action
    replan = False              # discard this plan, plan a DIFFERENT one
    terminal = False            # a valid outcome — never retry around it
    code = "E_AGENT"

    def __init__(self, message: str, **context):
        super().__init__(message)
        self.message = message
        self.context = context  # forensics for the trace (never shown raw to the user)


class TransientError(AgentError):
    """Rate limit, timeout, 5xx — retry the same plan with backoff."""
    retryable = True
    code = "E_TRANSIENT"


class Cancelled(AgentError):
    """The user withdrew rather than answering a question we put to them.

    Terminal, but not a refusal: "never mind" is a perfectly reasonable thing to say to a
    clarification, and reporting it as out-of-scope tells someone their input was wrong when
    it was exactly right. The distinction matters because the two produce different next
    moves — one invites rephrasing, the other invites a new question."""
    terminal = True
    code = "E_CANCELLED"


class ClarificationNeeded(AgentError):
    """Stop and ask the user. Not a failure — the system worked out that it cannot proceed
    honestly, which is the correct outcome when a mention matches five firms equally well.

    Neither retryable nor terminal: re-running the same question changes nothing, but the
    NEXT question (the user's answer) can succeed. `context` carries `question` and
    `options` so a caller can render a choice rather than a paragraph."""
    code = "E_CLARIFY"


class CapabilityGap(AgentError):
    """In scope, understood, and still unanswerable — the catalogue has no measure for it.

    Distinct from `OutOfScope`, which the gate raises before any work: that means "this data
    is not about that". This means "this data is about that, and the governed measures
    cannot express it", a judgement only reachable after seeing the column definitions.
    Telling a user their question was off-topic when it was merely unsupported is a lie
    about the system's own limits."""
    terminal = True
    code = "E_NO_CAPABILITY"


class PlanningError(AgentError):
    """Layer 1 — the question could not be turned into a runnable DAG (a cycle, a dangling
    edge, an empty plan). Worth replanning: these are usually a slip in the graph rather
    than a misunderstanding of the question."""
    replan = True
    code = "E_PLAN_DAG"


class MalformedPlanError(AgentError):
    """Layer 2 — schema-invalid output. Retry with the validation error fed back as a repair."""
    retryable = True
    code = "E_PLAN_MALFORMED"


class SemanticError(AgentError):
    """Layer 3 — schema-valid but wrong: invented metric, impossible join, fan-out. Re-plan;
    retrying the same prompt just reproduces it."""
    replan = True
    code = "E_SEMANTIC"


class NoJoinPathError(SemanticError):
    code = "E_NO_JOIN_PATH"


class FanoutError(SemanticError):
    """The money bug — aggregating a grain across a 1:many join double-counts."""
    code = "E_FANOUT_RISK"


class FilterTypeError(SemanticError):
    code = "E_FILTER_TYPE"


class PolicyDenied(AgentError):
    """RBAC/RLS denial — a CORRECT answer. Terminal; never fall back around it."""
    terminal = True
    code = "E_POLICY_DENIED"


class NoDataError(AgentError):
    """No rows / no accessible evidence — terminal for this layer; a supervisor may try another."""
    terminal = True
    code = "E_NO_DATA"


class EntityAmbiguous(AgentError):
    """Two candidates within the clarification band — a HITL gate, not a failure."""
    terminal = True
    code = "E_ENTITY_AMBIGUOUS"


class OutOfScope(AgentError):
    terminal = True
    code = "E_OUT_OF_SCOPE"


class BudgetExceeded(AgentError):
    """Global wall-clock / call-count tripwire — return partial results honestly."""
    terminal = True
    code = "E_BUDGET_EXCEEDED"
