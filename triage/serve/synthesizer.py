"""Answer synthesis — prose from the model, numbers from state.

The last node, and the one with the most obvious way to ruin everything upstream. Four
validation layers exist to stop the system computing a wrong number; a synthesiser that
retypes the results into a sentence hands that guarantee straight back, because a model
copying "195" from a table it was shown is a model that can copy "159".

So it never writes a figure. It writes prose with PLACEHOLDERS, and the deterministic half
substitutes the real table out of executor state:

    "Hospira has the most shortage records.\\n\\n{{table:top_firms}}\\n\\nTheir agreements
     allow termination for material breach after a 30-day cure period [CONTRACT-0009#014]."

`{{table:top_firms}}` is replaced with the rows that node actually returned, rendered here,
never round-tripped through the model. The numbers a reader sees came out of SQLite and
went nowhere else. What the model contributes is the part it is genuinely good at: which
result answers the question, in what order, and what it means.

Citations get the same treatment in reverse — they cannot be substituted, only checked, so
`semantic.check_citations` (validation layer 4, already in the repo and previously unused
by anything) verifies every `[chunk_id]` against what retrieval actually returned. A
hallucinated citation is removed rather than shown, because a fabricated source is worse
than an uncited claim.
"""
from __future__ import annotations
import re

from pydantic import BaseModel, ConfigDict, ValidationError

from . import semantic
from ..core import prompts
from ..core.errors import TransientError
from ..core.llm import json_schema_for

TABLE_REF = re.compile(r"\{\{table:([A-Za-z0-9_\-]+)\}\}")
CITE_REF = re.compile(r"\[([A-Za-z0-9_\-#\.]+)\]")

MAX_ROWS_SHOWN = 20
PREVIEW_ROWS = 8            # how much of a result the model is shown, to choose and describe
PREVIEW_CHARS = 420         # per passage


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str          # prose; {{table:node_id}} for results, [chunk_id] for sources
    tables_used: list[str]
    citations_used: list[str]


SCHEMA = json_schema_for(Answer)

# The text lives in prompts/agents.yaml — see triage/prompts.py for why, and
# `python -m triage.core.prompts synth "<question>"` to see a full assembled request.
SYSTEM = prompts.system("synth")


def render_table(rows: list[dict], limit: int = MAX_ROWS_SHOWN) -> str:
    """The deterministic renderer. Also used for the model's preview, so what it reasons
    about and what the reader sees cannot diverge in shape."""
    if not rows:
        return "  (no rows)"
    cols = list(rows[0].keys())

    def cell(v):
        if v is None:
            return "—"                      # NULL is data here; show it as absent
        if isinstance(v, float):
            return f"{v:,.3f}" if abs(v) < 1000 else f"{v:,.0f}"
        s = str(v)
        return s if len(s) <= 46 else s[:45] + "…"

    shown = rows[:limit]
    widths = {c: max(len(c), *(len(cell(r[c])) for r in shown)) for c in cols}
    head = "  " + "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  " + "  ".join("-" * widths[c] for c in cols)
    body = ["  " + "  ".join(cell(r[c]).ljust(widths[c]) for c in cols) for r in shown]
    out = [head, sep, *body]
    if len(rows) > limit:
        out.append(f"  … and {len(rows) - limit} more rows")
    return "\n".join(out)


def build_user_prompt(question: str, tables: dict[str, list[dict]],
                      citations: list[dict], failures: dict | None = None) -> str:
    parts = [f"QUESTION\n{question}"]
    if tables:
        blocks = []
        for nid, rows in tables.items():
            blocks.append(f"[{nid}]  {len(rows)} row(s)\n"
                          f"{render_table(rows, PREVIEW_ROWS)}")
        parts.append("RESULT TABLES — refer to these as {{table:ID}}; do not retype them\n"
                     + "\n\n".join(blocks))
    if citations:
        blocks = [f"[{c['chunk_id']}] {c.get('registrant') or c.get('title') or ''}\n"
                  f"  {' '.join((c.get('text') or '').split())[:PREVIEW_CHARS]}"
                  for c in citations]
        parts.append("SOURCE PASSAGES — cite as [chunk_id]\n" + "\n\n".join(blocks))
    if failures:
        parts.append("NOT ANSWERED — say so plainly, do not imply the results cover it\n"
                     + "\n".join(f"  {nid}: {f.get('message', '')}"
                                 for nid, f in failures.items()))
    if not tables and not citations:
        parts.append("NOTHING WAS RETRIEVED. Say so; do not invent an answer.")
    return "\n\n".join(parts)


def substitute(text: str, tables: dict[str, list[dict]],
               retrieved_ids: list[str]) -> tuple[str, dict]:
    """Deterministic post-processing. Returns (final text, report).

    Three things happen, none of which the model participates in: real tables replace their
    placeholders, a placeholder naming a node that does not exist is removed rather than
    left as literal braces, and citations are checked against what retrieval returned.
    """
    report: dict = {"tables_inserted": [], "unknown_tables": [], "hallucinated_citations": []}

    # Order matters. Citation stripping and whitespace tidying operate on PROSE; the tables
    # are column-aligned text that any whitespace collapse would destroy. So all the text
    # surgery happens while the tables are still placeholders, and they go in last.
    cited = CITE_REF.findall(text)
    for b in dict.fromkeys(semantic.check_citations(cited, retrieved_ids)):   # layer 4
        # Strip the marker, keep the sentence. The claim may still be sound; the citation
        # is not, and showing a fabricated source is worse than showing none.
        text = text.replace(f"[{b}]", "")
        report["hallucinated_citations"].append(b)

    text = re.sub(r"\s+([.,;:])", r"\1", text)      # a stripped citation strands its space
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)

    def _table(match: re.Match) -> str:
        nid = match.group(1)
        if nid not in tables:
            report["unknown_tables"].append(nid)
            return ""
        report["tables_inserted"].append(nid)
        # Forced onto its own block. The prompt asks for the placeholder on its own line and
        # the model does not always oblige — "{{table:x}} recalls are attributed to Hospira"
        # inlined a three-line table into a sentence, so the last row ran into the prose.
        # Where the table goes is a layout decision; it should not depend on the model
        # remembering a formatting instruction.
        return "\n\n" + render_table(tables[nid]) + "\n\n"

    out = TABLE_REF.sub(_table, text)
    out = re.sub(r"\n{3,}", "\n\n", out)
    # Strip blank LINES, not whitespace: `.strip()` ate the leading indent of a table that
    # began the answer, breaking its column alignment against every row below it.
    return out.strip("\n"), report


class Synthesizer:
    """`llm` must expose `json(system, user, schema) -> dict`."""

    def __init__(self, llm, effort: str | None = None):
        self.llm = llm
        self.effort = effort

    def run(self, question: str, tables: dict[str, list[dict]], citations: list[dict],
            failures: dict | None = None) -> dict:
        user = build_user_prompt(question, tables, citations, failures)
        try:
            raw = self.llm.json(SYSTEM, user, SCHEMA, effort=self.effort)
        except Exception as e:
            raise TransientError("The answer could not be written just now.",
                                 detail=f"{type(e).__name__}: {e}") from e
        try:
            parsed = Answer.model_validate(raw)
        except ValidationError as e:
            raise TransientError("The answer could not be written just now.",
                                 detail="synthesis output failed validation",
                                 errors=e.errors(include_url=False)) from e

        text, report = substitute(parsed.answer, tables,
                                  [c["chunk_id"] for c in citations])
        # A result the model never referenced is still the answer to a question the user
        # asked. Appending beats silently dropping it.
        missing = [nid for nid in tables if nid not in report["tables_inserted"]]
        for nid in missing:
            text += f"\n\n{render_table(tables[nid])}"
        report["appended_unreferenced"] = missing
        return {"answer": text, "trace": {**report, "raw": parsed.model_dump()}}
