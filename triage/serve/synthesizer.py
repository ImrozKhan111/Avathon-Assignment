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
    # The relevance judgement, made where the question and the passages are both in view.
    # Retrieval hands over its best candidates whether or not any of them are about what was
    # asked; RRF ranks and a cross-encoder scores, but neither can abstain. This is the
    # document side of the SQL agent's `answerable`: the one place the system can notice that
    # the passages are off-subject, said in a typed field rather than left to prose.
    passages_answer_question: bool = True
    unsupported_note: str = ""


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
                      citations: list[dict], failures: dict | None = None,
                      found_nothing: list[dict] | None = None) -> str:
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
    if found_nothing:
        # A node that RAN and found nothing is not a failure and never appears above. Left
        # unsaid, an answer built on the half that did return something reads as though both
        # halves agreed — the quietest way to be wrong about what was checked.
        parts.append(
            "SEARCHED AND FOUND NOTHING — this part of the question is UNANSWERED. Say so "
            "explicitly; do not let the rest of the answer imply it was covered\n"
            + "\n".join(f"  {n['id']} ({n['kind']}): {n['question']}" for n in found_nothing))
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


def temporal_caveat(con, tables: dict, citations: list[dict]) -> str:
    """A warning the answer must carry when its two halves come from different decades.

    THE DEFECT THIS FIXES. Two sources can be on unrelated clocks. This corpus once held
    supply agreements filed 2001–2006, while the shortage feed does not begin until 2012, so
    "Hospira has 195 shortages, and its contract says X about termination" joined a 2026 fact
    to a document predating the entire feed — fluent, sourced, and quietly misleading. Those
    documents have been removed and this no longer fires on the current corpus; the guard
    stays because the failure belongs to joining sources rather than to that one corpus, and
    the next document set added here could reintroduce it without anyone noticing.

    Deterministic, and computed from the DOCUMENTS ACTUALLY CITED rather than from the
    corpus as a whole, so it says something specific or nothing. Left to the model this would
    be advice it sometimes remembers to give; the whole point of substituting figures from
    state is that the parts which must be true are not the model's to forget.
    """
    if not tables or not citations:
        return ""                       # single-source answers have no clocks to reconcile
    doc_ids = sorted({c.get("doc_id") for c in citations if c.get("doc_id")})
    if not doc_ids:
        return ""
    q = ",".join("?" * len(doc_ids))
    row = con.execute(f"SELECT MIN(file_date), MAX(file_date) FROM documents "
                      f"WHERE doc_id IN ({q}) AND file_date IS NOT NULL", doc_ids).fetchone()
    if not row or not row[0]:
        return ""
    doc_lo, doc_hi = row[0], row[1]

    starts = [r[0] for r in (
        con.execute("SELECT MIN(initial_posting_date) FROM shortages").fetchone(),
        con.execute("SELECT MIN(recall_initiation_date) FROM recalls").fetchone()) if r and r[0]]
    if not starts:
        return ""
    feed_start = min(starts)
    if doc_hi >= feed_start:
        return ""                       # the clocks overlap; nothing to warn about

    return (f"\n\nNote on dates: the figures above come from FDA records beginning "
            f"{feed_start[:4]}, while the document text is from {doc_lo[:4]}"
            f"{'' if doc_lo[:4] == doc_hi[:4] else f'–{doc_hi[:4]}'} — entirely before that "
            f"period. Read the passages as evidence of what documents of this kind say, "
            f"not as the terms governing the events counted here.")


def partial_year_caveat(con, tables: dict) -> str:
    """A warning for a table that ranks a PARTIAL year against full ones.

    Both feeds stop where the snapshot was taken, so the newest year holds about eight
    months. `posting_year` and `recall_year` are first-class dimensions, which makes
    "2025 versus 2026" a question the catalogue actively invites — and the honest-looking
    answer, "there were more recalls in 2025 than 2026", is an artefact of the calendar.

    The SQL agent is told this in its column hints, and it still does not reach the reader:
    the synthesiser never sees the catalogue, only the rows. So the note is appended here,
    where the numbers are, rather than hoped for from a model that was told upstream.
    """
    partial = {}
    for table, col in (("shortages", "initial_posting_date"), ("recalls", "recall_initiation_date")):
        row = con.execute(f"SELECT MAX({col}) FROM {table}").fetchone()
        if row and row[0] and row[0][5:] < "12-31":
            partial[row[0][:4]] = row[0]

    hit = None
    for rows in tables.values():
        for r in rows or []:
            for key, value in r.items():
                if "year" in key.lower() and str(value) in partial:
                    hit = str(value)
    if not hit:
        return ""
    return (f"\n\nNote on {hit}: the data ends {partial[hit]}, so {hit} is a partial year "
            f"and is not comparable with the full years beside it.")


def unsupported_passages_caveat(citations: list[dict], parsed) -> str:
    """A note when the passages retrieved did not address what was asked.

    THE DEFECT THIS FIXES. Retrieval always returns its best k, relevant or not. RRF ranks
    and a cross-encoder scores, but neither can say "none of these are about the question" —
    both are ordering functions with no abstention. So a document node could come back full
    of passages about the right company and the wrong subject, and the answer would cite them
    correctly and read as evidence. That is worse than a refusal, and worse than the empty
    case, which at least announces itself.

    WHY THE SYNTHESIZER. It is the only stage holding the question and the passages at the
    same time, and it must already decide what the passages say in order to write anything.
    Asking it for that judgement in a typed field costs no extra call and no extra model —
    it is the document side of the SQL agent's `answerable`.

    WHAT THIS IS NOT. It is not a model grading its own prose. The flag is set from the
    EVIDENCE, before the prose exists, and it is acted on here deterministically rather than
    left as a sentence the same model might soften. If the flag were about the answer's
    quality it would be the judge-marks-own-homework problem; it is about the inputs.
    """
    if not citations or getattr(parsed, "passages_answer_question", True):
        return ""
    note = (getattr(parsed, "unsupported_note", "") or "").strip()
    detail = f" — {note.rstrip('.')}." if note else "."
    return (f"\n\nOn the document side: the passages retrieved do not answer what was asked"
            f"{detail} They are cited above because they were what the search returned, not "
            f"because they support the question; treat that part as unanswered.")


def empty_node_caveat(found_nothing: list[dict] | None) -> str:
    """A note naming the part of the question nothing was found for.

    THE DEFECT THIS FIXES. `failures` holds nodes that RAISED. A node that ran cleanly and
    returned zero rows or zero passages is not a failure — the query was valid and the
    answer was genuinely empty — so it never reached the prompt, and synthesis was handed
    rows from one half of a question with no indication the other half came back empty. The
    citation check stops a fabricated source; nothing stopped an answer that simply did not
    mention the half it could not support, which reads as though both halves agreed.

    Deterministic and appended after substitution, for the same reason the figures are
    substituted rather than written: what must be true is not the model's to forget. The
    prompt above asks for the same thing, and this is what makes it a guarantee.
    """
    if not found_nothing:
        return ""
    kinds = {n["kind"] for n in found_nothing}
    where = ("the documents" if kinds == {"docs"} else
             "the tables" if kinds == {"sql"} else "the tables or the documents")
    asked = "; ".join(n["question"] for n in found_nothing)
    return (f"\n\nNot answered: nothing was found in {where} for — {asked}. That part of the "
            f"question is unanswered rather than answered in the negative; treat anything "
            f"above as covering only the rest of it.")


def related_entity_caveat(con, resolved: list) -> str:
    """A note when the firm answered about has RELATED entities carrying their own rows.

    "How many recalls does Pfizer have" resolved to PFIZER, INC — correctly, at an exact
    match — and returned 123. But Hospira is recorded as "a Pfizer Company" with
    `parent = Pfizer`, and holds 161 recalls and 195 shortages of its own. The answer was
    precise about a legal entity and wrong for anyone asking about Pfizer as a supplier.

    Which reading is right depends on the question, and the system cannot know: a regulatory
    filing is about the entity, a procurement decision about the group. So it says which one
    it used and what the other would add, rather than silently picking.

    Uses the DECLARED `parent` column, not a name-similarity guess — the feeds publish it,
    and only 7 firms have one, so this fires rarely and means something when it does.
    """
    if not resolved:
        return ""
    notes = []
    for firm_id, surface in resolved:
        row = con.execute("SELECT name FROM firms WHERE firm_id = ?", (firm_id,)).fetchone()
        if not row:
            continue
        kids = con.execute(
            """SELECT f.name,
                      (SELECT COUNT(*) FROM recalls r WHERE r.firm_id = f.firm_id),
                      (SELECT COUNT(*) FROM shortages s WHERE s.firm_id = f.firm_id)
               FROM firms f WHERE f.parent IS NOT NULL AND f.firm_id != ?
                 AND lower(f.parent) = lower(?)""", (firm_id, surface)).fetchall()
        kids = [k for k in kids if (k[1] + k[2]) > 0]
        if not kids:
            continue
        listed = "; ".join(f"{n} ({r} recalls, {s} shortages)" for n, r, s in kids[:3])
        notes.append(f"The figures are for {row[0]} alone. {surface} also owns "
                     f"{listed}, counted separately here.")
    return ("\n\nNote on company structure: " + " ".join(notes)) if notes else ""


class Synthesizer:
    """`llm` must expose `json(system, user, schema) -> dict`."""

    def __init__(self, llm, effort: str | None = None):
        self.llm = llm
        self.effort = effort

    def run(self, question: str, tables: dict[str, list[dict]], citations: list[dict],
            failures: dict | None = None, con=None, resolved: list | None = None,
            found_nothing: list[dict] | None = None) -> dict:
        user = build_user_prompt(question, tables, citations, failures, found_nothing)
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

        # Appended after substitution, so it cannot be reworded, dropped or contradicted by
        # the model that wrote the prose above it.
        # Neither needs a connection: both are facts about what this run retrieved.
        for name, note in (("empty_node_caveat", empty_node_caveat(found_nothing)),
                           ("unsupported_passages_caveat",
                            unsupported_passages_caveat(citations, parsed))):
            if note:
                text += note
                report[name] = True
        report["passages_answer_question"] = parsed.passages_answer_question
        if con is not None:
            for name, note in (("temporal_caveat", temporal_caveat(con, tables, citations)),
                               ("partial_year_caveat", partial_year_caveat(con, tables)),
                               ("related_entity_caveat",
                                related_entity_caveat(con, resolved or []))):
                if note:
                    text += note
                    report[name] = True
        return {"answer": text, "trace": {**report, "raw": parsed.model_dump()}}
