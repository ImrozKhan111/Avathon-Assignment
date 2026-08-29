"""Adjudicating uncertain mention links — with a subject-matter expert as the backstop.

Mention linking splits cleanly into two populations, and only one of them is hard.

    PHRASE evidence      "Fresenius Kabi" appears as adjacent capitalised words.
                         Unambiguous. Auto-accepted, never adjudicated.

    LEAD-TOKEN evidence  Only "Baxter" appears, not "Baxter Healthcare". Necessary, because
                         people write "Baxter shall deliver" — requiring the full phrase
                         found Baxter in 7 chunks where the corpus names it in 93. But it
                         cannot decide two things on its own.

Those two things are exactly what heuristics failed at, and the failures were instructive:

  * IS IT A COMPANY AT ALL? Document frequency could not tell "baxter" (7.5% of chunks, the
    highest of any candidate) from "standard" (3.3%). Capitalisation did better — every real
    company token is capitalised 100% of the time and the ordinary words sit at 0-49% — but
    it cannot separate a company from a place, so "China" and "Jersey" survived as China Gel
    Inc and Jersey Shore Supplements.

  * WHICH company? "mylan" leads seven firms, "sanofi" five. No amount of string evidence
    picks between a parent and its subsidiaries; only the surrounding text can.

Both are judgements about language in context, which is what the model is for. It is asked
once per TOKEN rather than once per pair — "is 'China' in this corpus the country or the
company" is one decision covering all twenty of its chunks, so 422 uncertain pairs become 82
calls.

WHY AN SME QUEUE AND NOT JUST A VERDICT

The adjudicator is a model, and a wrong link here is invisible downstream: a passage
attributed to the wrong company still reads fluently and still carries a citation. So every
verdict records how it was reached and how sure it was, and anything short of confident is
parked in `pending_sme` rather than used. The expert reviews a queue of tens, not a corpus of
thousands, and their decision is stored so it is never asked again.
"""
from __future__ import annotations
import json
from collections import defaultdict
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, ValidationError

from ..llm import json_schema_for
from .. import prompts

MAX_CONTEXTS = 4          # passages shown per decision
CONTEXT_CHARS = 260


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_a_company: bool          # in THIS corpus, does the token name a company at all?
    firm_id: str                # which candidate, or "" for none / cannot tell
    confidence: str             # "high" | "low"
    reason: str                 # one line, for the SME reading the queue


SCHEMA = json_schema_for(Verdict)


@dataclass
class Decision:
    token: str
    candidates: list[str]
    verdict: Verdict | None = None
    error: str | None = None

    @property
    def status(self) -> str:
        """`accepted` | `rejected` | `pending_sme`.

        Only a confident positive is used. "Low confidence yes" and any failure go to the
        expert — a wrong link is invisible downstream, so the default has to be to ask."""
        if self.error or self.verdict is None:
            return "pending_sme"
        if not self.verdict.is_a_company:
            return "rejected"
        if self.verdict.confidence != "high" or not self.verdict.firm_id:
            return "pending_sme"
        return "accepted"

    def as_row(self) -> dict:
        v = self.verdict
        return {"token": self.token, "status": self.status,
                "firm_id": (v.firm_id if v else "") or "",
                "confidence": (v.confidence if v else "") or "",
                "reason": (v.reason if v else self.error or "")[:300],
                "candidates": json.dumps(self.candidates)}


def build_user_prompt(token: str, candidates: list[tuple[str, str]],
                      contexts: list[str]) -> str:
    """`candidates` is [(firm_id, name)]; `contexts` are passages containing the token."""
    cand = "\n".join(f"  {fid}   {name}" for fid, name in candidates)
    ctx = "\n\n".join(f"  ...{c.strip()}..." for c in contexts[:MAX_CONTEXTS])
    return (f'TOKEN\n  "{token}"\n\n'
            f"CANDIDATE FIRMS registered under that name\n{cand}\n\n"
            f"HOW IT IS USED IN THE DOCUMENTS\n{ctx}")


class Adjudicator:
    """`llm` must expose `json(system, user, schema) -> dict`."""

    def __init__(self, llm, effort: str | None = None):
        self.llm = llm
        self.effort = effort
        self.system = prompts.system("adjudicator")

    def decide(self, token: str, candidates: list[tuple[str, str]],
               contexts: list[str]) -> Decision:
        d = Decision(token=token, candidates=[fid for fid, _n in candidates])
        try:
            raw = self.llm.json(self.system,
                                build_user_prompt(token, candidates, contexts),
                                SCHEMA, effort=self.effort)
            d.verdict = Verdict.model_validate(raw)
        except Exception as e:                     # a failure parks it, never drops it
            d.error = f"{type(e).__name__}: {str(e)[:160]}"
            return d
        if d.verdict.firm_id and d.verdict.firm_id not in d.candidates:
            # A firm_id nobody offered is not a verdict. Park it rather than trust it.
            d.error = f"returned firm_id {d.verdict.firm_id!r}, not among the candidates"
        return d


def group_for_adjudication(mentions, chunk_text: dict[str, str]
                           ) -> dict[str, tuple[set[str], list[str]]]:
    """token -> (candidate firm ids, sample passages). One decision per token, not per pair."""
    grouped: dict[str, tuple[set[str], list[str]]] = {}
    by_token: dict[str, list] = defaultdict(list)
    for m in mentions:
        if m.n_tokens == 1:                        # phrase evidence needs no adjudication
            by_token[m.surface.split()[0]].append(m)
    for token, ms in by_token.items():
        firms = {m.firm_id for m in ms}
        contexts = []
        for m in ms[:MAX_CONTEXTS]:
            text = chunk_text.get(m.chunk_id, "")
            low = text.lower().find(token)
            start = max(0, low - CONTEXT_CHARS // 2)
            contexts.append(" ".join(text[start:start + CONTEXT_CHARS].split()))
        grouped[token] = (firms, contexts)
    return grouped
