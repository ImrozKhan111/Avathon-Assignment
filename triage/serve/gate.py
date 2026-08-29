"""The gate — node 1. Guardrails and query transformation in ONE model call.

Everything downstream assumes it is looking at a well-formed, in-scope, SELF-CONTAINED
question. Producing that is a language problem, and this module used to
pretend otherwise: injection detection was a regex alternation, scope was a stemmed-token
coverage ratio against a threshold fitted to 26 eval cases, decomposition was a split on
"and" guarded by a clause-cue regex, and coreference was a pronoun regex that could only
see other clauses of the same sentence. Every one of those was a language model
reimplemented in `re`, and each carried a hand-tuned constant that had to be re-fitted
whenever the data moved.

They are gone. One Claude call now does guardrails, scope and reframing together, because
they are the same judgement made about the same sentence — deciding whether "and what about
its recalls" is in scope REQUIRES knowing that "its" means Hospira, which requires the
conversation. Splitting that into three passes meant three chances to disagree.

What this module deliberately does NOT do:

  * resolve entities. It reports MENTIONS — the surface strings a person wrote. Turning
    "Hospira" into a firm_id belongs to the entity linker, downstream, which already exists
    and already handles the messy part (six spellings, four parent clauses). Doing it here
    would create a second copy of entity resolution that drifts from the first.
  * decompose. It returns ONE self-contained question, however compound. Breaking that
    into work is planning: it means deciding which of the two executors (SQL query plan,
    document retrieval) each piece belongs to and how the pieces DEPEND on each other —
    "find the top firms, then search those firms' contracts" is an edge in a DAG, not two
    siblings in a list. A flat list of subquestions cannot express that edge, and the gate
    has neither the catalogue nor the resolved entities needed to decide it anyway.
  * touch the database. The gate has no connection. Its only knowledge of what is in scope
    is the catalogue description passed to it, so the same gate works against any corpus.

What survives as deterministic code is the part that is not judgement: Unicode
normalisation, the empty check, and the length bound. Those are hygiene and resource limits,
not language understanding.
"""
from __future__ import annotations
import unicodedata
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator
from typing import Literal

from ..core import catalog
from ..core import prompts
from ..core.errors import AgentError, Cancelled, OutOfScope, TransientError
from ..core.llm import json_schema_for
from .session import Turn, render_history

MAX_CHARS = 2000


class GuardrailBlocked(AgentError):
    """Input refused before any work was done. Terminal: re-asking the same thing verbatim
    cannot succeed, so nothing downstream should retry around it."""
    terminal = True
    code = "E_GUARDRAIL"


@dataclass
class GateResult:
    original: str
    normalized: str
    question: str                                        # reframed, self-contained, ONE
    mentions: list[str] = field(default_factory=list)    # SURFACES, unresolved on purpose
    rewritten: bool = False                              # did history change the question?
    # Whether this turn answers a clarification WE asked, and which option it picked. Carried
    # on the result rather than left in `raw` because the caller acts on it: it is the
    # difference between resuming the pipeline and re-running it from the planner.
    answers_clarification: bool = False
    chosen_option: int = 0
    notes: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)              # the model's JSON, for the trace

    def as_trace(self) -> dict:
        return {"normalized": self.normalized, "question": self.question,
                "mentions": self.mentions, "rewritten_from_history": self.rewritten,
                "answers_clarification": self.answers_clarification,
                "chosen_option": self.chosen_option, "notes": self.notes}


# ---------------------------------------------------------------- normalisation
# Not a heuristic — Unicode hygiene. A smart quote and an ASCII apostrophe are the same
# character to a reader and different bytes to a tokeniser, and that difference should never
# reach a model, an index, or a cache key.
_SMART = {"‘": "'", "’": "'", "“": '"', "”": '"',
          "–": "-", "—": "-", " ": " "}


def normalize_text(q: str) -> str:
    q = unicodedata.normalize("NFKC", q or "")
    q = "".join(_SMART.get(ch, ch) for ch in q)
    q = "".join(ch for ch in q if ch == "\n" or ch == "\t" or not unicodedata.category(ch).startswith("C"))
    return " ".join(q.split())


# ---------------------------------------------------------------- the scope description
def describe_scope(doc_types: list[str] | None = None) -> str:
    """What this system can answer, generated FROM the catalogue rather than written down.

    This is the same principle the rest of the repo follows: add a metric to `catalog.py`
    and the gate's notion of "in scope" widens on the next call, with no second list to
    update and no chance of the two drifting apart. `doc_types` comes from the caller
    (`SELECT DISTINCT doc_type FROM documents`) so the gate itself needs no connection.
    """
    # SUBJECTS FIRST, and this is not presentation. Scope used to be the list of declared
    # metric names, which was a fair description only while a metric existed per table. Once
    # most measures became composed at runtime the declared list stopped naming products,
    # documents, firms or chunks — and the gate, reading that list as the whole of what the
    # system holds, began REFUSING "how many marketed products are there" as off-topic.
    # Verified against the model: blocked 3/3 on the trimmed list, answered 3/3 with the
    # subjects restored. A front door that turns answerable questions away is the worst
    # failure in the system, because nothing downstream ever sees them.
    subjects = "\n".join(f"  - {t}: {catalog.TABLE_DESC.get(t, '')}"
                         for t in sorted(catalog.TABLES))
    metrics = "\n".join(f"  - {name}: {m['desc']} (per {m['grain']})"
                        for name, m in catalog.METRICS.items())
    dims = ", ".join(catalog.DIMENSIONS)
    docs = ", ".join(doc_types) if doc_types else "supply agreements and risk disclosures"
    return (
        "STRUCTURED SIDE — these subjects can be counted, totalled, averaged, ranked, "
        "grouped and filtered, in any combination:\n"
        f"{subjects}\n\n"
        "A few measures have settled names. This is a SAMPLE, not the menu — any other "
        "count, total, average or distinct count is composed from a column when a question "
        "needs one, so do not judge scope by whether a question matches something here:\n"
        f"{metrics}\n\n"
        f"Groupable/filterable attributes: {dims}\n\n"
        f"DOCUMENT SIDE — full text, searchable by meaning or exact clause: {docs}.\n"
        "Typical document questions concern contract obligations and remedies (termination, "
        "breach, cure periods, force majeure, indemnification, warranty, supply continuity) "
        "and disclosed supply-chain risks."
    )


# The text lives in prompts/agents.yaml — see triage/prompts.py for why, and
# `python -m triage.core.prompts gate "<question>"` to see a full assembled request.
SYSTEM = prompts.system("gate")


class GateOutput(BaseModel):
    """The gate's output contract, defined once and used twice.

    `json_schema_for(GateOutput)` is what constrains the sampler, and
    `GateOutput.model_validate` is what checks what comes back. Both from this one class, on
    purpose: a hand-written schema sitting next to a parser that reads it is the classic
    two-definitions-that-drift bug, and it drifts SILENTLY — a stale schema still produces
    valid JSON, just JSON the parser then rejects for reasons no one can see from the wire.

    The split of responsibility between the two halves is the interesting part. Constrained
    sampling guarantees SYNTAX: the fields exist, the types are right, `block_stage` is one
    of four strings. It cannot express agreement BETWEEN fields — "blocked implies a reason",
    "not blocked implies something to answer" are not properties any JSON Schema can state.
    So the sampler makes malformed output impossible and the validators below make
    incoherent output impossible, and neither one subsumes the other.

    Note what is NOT here: a list of subquestions. One question in, one question out. The
    decomposition into SQL work and document work — and the dependencies between them —
    is the planner's typed DAG, built downstream from resolved entities.
    """
    model_config = ConfigDict(extra="forbid")

    blocked: bool
    block_stage: Literal["", "injection", "scope", "cancelled"]
    block_reason: str            # one sentence, addressed to the user, no jargon
    question: str                # the reframed, self-contained question — exactly one
    mentions: list[str]          # entity SURFACES, unresolved
    rewritten_from_history: bool
    # When the previous turn ASKED the user something, this says whether this turn answers it
    # and which option was picked (1-based; 0 = not an answer). It is the gate's job because
    # the gate is the only node that sees the conversation — and because "actually, never
    # mind, show me shortages instead" has to keep working, which it only does if every reply
    # still passes through here rather than being routed straight back to the agent that
    # asked.
    answers_clarification: bool
    chosen_option: int
    notes: str                   # one short line on what changed and why

    @field_validator("mentions", mode="after")
    @classmethod
    def _drop_blanks(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()]

    @model_validator(mode="after")
    def _coherent(self) -> "GateOutput":
        if self.blocked:
            if not self.block_stage:
                raise ValueError("a refusal must name which guardrail refused it")
            if not self.block_reason.strip():
                raise ValueError("a refusal must carry a reason the user can act on")
            # A refusal answers nothing. Emptying these here means no caller downstream has
            # to remember that a question on a blocked result is meaningless.
            self.question = ""
            self.mentions = []
            return self
        if self.block_stage or self.block_reason.strip():
            raise ValueError("an allowed question must not carry a block stage or reason")
        self.question = self.question.strip()
        if not self.question:
            # Well-formed JSON that says nothing. Falling back to the unreframed text here
            # would silently undo the reframing this whole node exists to do.
            raise ValueError("an allowed question must carry the reframed question")
        return self


SCHEMA = json_schema_for(GateOutput)


def build_user_prompt(normalized: str, history: list[Turn], scope: str) -> str:
    parts = [f"WHAT THIS SYSTEM HOLDS\n{scope}"]
    rendered = render_history(history)
    if rendered:
        parts.append("CONVERSATION SO FAR (oldest first)\n" + rendered)
    else:
        parts.append("CONVERSATION SO FAR\n(none — this is the first turn)")
    parts.append(f"NEW QUESTION\n{normalized}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- the gate
class Gate:
    """Guardrails + query transformation as one model call.

    `llm` is required and must expose `json(system, user, schema) -> dict` — that is
    `triage.core.llm.Claude`, or a fake in tests. There is no rule-based fallback any more:
    a fallback that silently produces worse answers is harder to debug than an error, and
    the rules it fell back to were the thing that made this node wrong.
    """

    def __init__(self, llm, doc_types: list[str] | None = None,
                 effort: str | None = None):
        self.llm = llm
        self.scope = describe_scope(doc_types)
        self.effort = effort

    def check(self, question: str, history: list[Turn] | None = None) -> GateResult:
        original = question or ""
        if not original.strip():
            raise GuardrailBlocked("Ask a question.", stage="empty")
        if len(original) > MAX_CHARS:
            raise GuardrailBlocked(
                f"Question is {len(original)} characters; the limit is {MAX_CHARS}.",
                stage="length", length=len(original))

        normalized = normalize_text(original)
        notes: list[str] = []
        if normalized != original.strip():
            notes.append("normalised text")

        history = history or []
        user = build_user_prompt(normalized, history, self.scope)
        try:
            raw = self.llm.json(SYSTEM, user, SCHEMA, effort=self.effort)
        except Exception as e:
            # A model failure must not be reported as a refusal — those mean different
            # things to a caller, and only one of them is worth retrying.
            raise TransientError(
                "The question could not be processed just now.",
                detail=f"{type(e).__name__}: {e}") from e

        try:
            out = GateOutput.model_validate(raw)
        except ValidationError as e:
            # Syntactically valid (the sampler guaranteed that) but incoherent. Same
            # treatment as a transport failure: it is our problem, not the user's.
            raise TransientError(
                "The question could not be processed just now.",
                detail="gate output failed validation",
                errors=e.errors(include_url=False)) from e

        if out.blocked:
            if out.block_stage == "scope":
                raise OutOfScope(out.block_reason, reason=out.notes)
            if out.block_stage == "cancelled":
                raise Cancelled(out.block_reason or "Dropped that one.", stage="cancelled")
            raise GuardrailBlocked(out.block_reason, stage=out.block_stage)

        if out.rewritten_from_history:
            notes.append("reframed against conversation history")
        if out.notes:
            notes.append(out.notes)

        return GateResult(original=original, normalized=normalized, question=out.question,
                          mentions=out.mentions, rewritten=out.rewritten_from_history,
                          answers_clarification=out.answers_clarification,
                          chosen_option=out.chosen_option,
                          notes=notes, raw=out.model_dump())
