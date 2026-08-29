"""Conversation state — the thing that makes a follow-up question answerable.

A single-shot QA system needs none of this. The moment questions arrive in sequence it
becomes load-bearing, because most real follow-ups are not self-contained:

    turn 1  "how many shortages does Hospira have"
    turn 2  "and what about its recalls"          <- means nothing on its own
    turn 3  "what does their contract say"        <- still means nothing on its own

Turns 2 and 3 are only answerable against turn 1. So the gate needs history, and history
needs somewhere to live that survives the process — a CLI invocation, an HTTP request, a
worker restart. Hence SQLite rather than an in-memory dict.

This module stores TEXT and MENTIONS, never resolved entities. A mention is the surface
string a person actually wrote ("Hospira", "the Pfizer subsidiary"); turning that into a
firm_id is the entity linker's job, downstream, and doing it here would put two independent
copies of entity resolution in the system. The gate's output is a self-contained question;
what that question denotes is somebody else's problem — and so is what work it implies.

Separate database file from `supply_qa.db` on purpose: the corpus DB is a build artefact
that `python -m data.ingest` recreates from scratch, and conversation history must not be
destroyed by rebuilding the corpus.
"""
from __future__ import annotations
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_DB_PATH = os.path.join(HERE, "data", "sessions.db")

# How many prior turns the gate is shown. Long enough that an entity introduced a few
# questions back is still reachable, short enough that the prompt stays small and the model
# is not resolving "it" against something twenty turns stale.
HISTORY_TURNS = 6

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  session_id   TEXT PRIMARY KEY,
  created_at   TEXT NOT NULL,
  last_used_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
  session_id     TEXT NOT NULL,
  ord            INTEGER NOT NULL,
  asked_at       TEXT NOT NULL,
  question       TEXT NOT NULL,        -- verbatim, as typed
  normalized     TEXT NOT NULL,
  reframed       TEXT NOT NULL,        -- self-contained; what the next turn resolves against
  mentions       TEXT NOT NULL,        -- JSON array: entity SURFACES, unresolved
  answer_summary TEXT,                 -- one line, so a later turn can refer to it
  pending        TEXT,                 -- JSON: a question this turn put to the USER, and
                                       -- which agent raised it: {agent, node, question,
                                       -- options, surface, status}
  resolved_by    INTEGER,              -- ord of the turn that answered it; NULL = still open
  blocked        INTEGER NOT NULL DEFAULT 0,
  block_stage    TEXT,
  PRIMARY KEY (session_id, ord),
  FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns(session_id, ord DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Turn:
    ord: int
    question: str
    normalized: str
    reframed: str = ""
    mentions: list[str] = field(default_factory=list)
    answer_summary: str | None = None
    pending: dict | None = None          # {"agent", "node", "question", "options", ...}
    resolved_by: int | None = None       # which later turn answered it
    closed_clarifications: int = 0       # how many open questions this turn superseded
    blocked: bool = False
    block_stage: str | None = None
    asked_at: str = ""

    def as_prompt_line(self) -> str:
        """How this turn is shown to the gate. Deliberately compact: the reframed question
        (which is self-contained) plus what it was about, not the raw text the user typed —
        replaying unreframed follow-ups would just re-introduce the ambiguity."""
        asked = self.reframed or self.normalized
        line = f"Q: {asked}"
        if self.mentions:
            line += f"\n   entities: {', '.join(self.mentions)}"
        if self.answer_summary:
            line += f"\n   answer: {self.answer_summary}"
        if self.pending and self.resolved_by is None:
            # Only while it is still OPEN. The next turn is very likely an ANSWER to this,
            # not a new question, and showing it is what lets the gate reframe "the second
            # one" into a question naming the firm — the same coreference machinery, applied
            # to a question we asked. Once answered it must disappear, or the gate keeps
            # being offered a choice that was already made.
            opts = "; ".join(f"{i + 1}. {o['name']}"
                             for i, o in enumerate(self.pending.get("options") or []))
            # "we asked" only when the user was actually given a choice. A capability gap
            # is something we TOLD them; labelling it a question invites the gate to treat
            # the next turn as an answer to one that was never asked.
            lead = "we asked" if opts else "we told the user"
            line += f"\n   {lead}: {self.pending.get('question')}"
            if opts:
                line += f"\n   options: {opts}"
        return line


def connect(path: str = SESSION_DB_PATH) -> sqlite3.Connection:
    # `:memory:` has no directory, and neither does a bare relative filename. Guard rather
    # than assume an absolute path — the eval runs in memory precisely so that scoring the
    # gate cannot write into somebody's real conversation history.
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    return con


class Session:
    """One conversation. Cheap to construct; owns its connection unless given one."""

    def __init__(self, session_id: str | None = None, con: sqlite3.Connection | None = None,
                 path: str = SESSION_DB_PATH):
        self._own = con is None
        self.con = con or connect(path)
        self.session_id = session_id or uuid.uuid4().hex[:12]
        now = _now()
        self.con.execute(
            "INSERT INTO sessions(session_id, created_at, last_used_at) VALUES (?,?,?) "
            "ON CONFLICT(session_id) DO UPDATE SET last_used_at = excluded.last_used_at",
            (self.session_id, now, now))
        self.con.commit()

    # ---- reading ------------------------------------------------------------
    def history(self, limit: int = HISTORY_TURNS) -> list[Turn]:
        """Most recent `limit` turns, oldest first (reading order for the prompt).

        Blocked turns are excluded: a refused question established no entity and no topic,
        so replaying it as context only invites the model to answer it on the next turn. A
        turn carrying an OPEN clarification is kept, though — it is the question the next
        turn is most likely answering. An answered one is not: leaving it in meant a choice
        the user already made kept being offered back to the gate for six more turns.
        """
        rows = self.con.execute(
            "SELECT * FROM turns WHERE session_id = ? "
            "AND (blocked = 0 OR (pending IS NOT NULL AND resolved_by IS NULL)) "
            "ORDER BY ord DESC LIMIT ?", (self.session_id, limit)).fetchall()
        return [_row_to_turn(r) for r in reversed(rows)]

    def all_turns(self) -> list[Turn]:
        rows = self.con.execute(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY ord", (self.session_id,))
        return [_row_to_turn(r) for r in rows]

    def next_ord(self) -> int:
        row = self.con.execute(
            "SELECT COALESCE(MAX(ord), 0) + 1 FROM turns WHERE session_id = ?",
            (self.session_id,)).fetchone()
        return row[0]

    # ---- writing ------------------------------------------------------------
    def record(self, question: str, normalized: str, reframed: str,
               mentions: list[str], *, answer_summary: str | None = None,
               pending: dict | None = None,
               blocked: bool = False, block_stage: str | None = None) -> Turn:
        turn = Turn(ord=self.next_ord(), question=question, normalized=normalized,
                    reframed=reframed, mentions=list(mentions),
                    answer_summary=answer_summary, pending=pending, blocked=blocked,
                    block_stage=block_stage, asked_at=_now())
        self.con.execute(
            "INSERT INTO turns(session_id, ord, asked_at, question, normalized, "
            "reframed, mentions, answer_summary, pending, blocked, block_stage) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (self.session_id, turn.ord, turn.asked_at, turn.question, turn.normalized,
             turn.reframed, json.dumps(turn.mentions), turn.answer_summary,
             json.dumps(pending) if pending else None,
             int(turn.blocked), turn.block_stage))
        self.con.execute("UPDATE sessions SET last_used_at = ? WHERE session_id = ?",
                         (turn.asked_at, self.session_id))
        self.con.commit()
        # A new turn always supersedes an older open question — whether it answered it,
        # ignored it, or was itself refused. Doing this inside `record` rather than at the
        # call sites makes "at most one clarification is ever open" an invariant of the
        # store: a caller that forgets leaves the gate being offered a dead choice for six
        # turns, and the path most likely to be forgotten is the error path.
        turn.closed_clarifications = self.resolve_pending(turn.ord)
        return turn

    def resolve_pending(self, by_ord: int) -> int:
        """Close every clarification still open before `by_ord`, marking it answered by that
        turn. Returns how many were closed.

        Called whenever a turn gets past the linker — whether it answered the question we
        asked or simply moved on. Both cases make the old clarification moot, and an
        unanswered one that is never closed keeps being rendered into the gate's prompt for
        `HISTORY_TURNS` turns, offering a choice that is no longer live.

        `ord < by_ord` so the answering turn can never close itself.
        """
        cur = self.con.execute(
            "UPDATE turns SET resolved_by = ? WHERE session_id = ? AND pending IS NOT NULL "
            "AND resolved_by IS NULL AND ord < ?", (by_ord, self.session_id, by_ord))
        self.con.commit()
        return cur.rowcount

    def open_clarification(self) -> Turn | None:
        """The clarification still awaiting an answer, if any."""
        row = self.con.execute(
            "SELECT * FROM turns WHERE session_id = ? AND pending IS NOT NULL "
            "AND resolved_by IS NULL ORDER BY ord DESC LIMIT 1", (self.session_id,)).fetchone()
        return _row_to_turn(row) if row else None

    def annotate_answer(self, ord_: int, summary: str) -> None:
        """Attach a one-line answer summary after the pipeline has run. Kept separate from
        `record` because the gate writes its turn before an answer exists."""
        self.con.execute(
            "UPDATE turns SET answer_summary = ? WHERE session_id = ? AND ord = ?",
            (summary, self.session_id, ord_))
        self.con.commit()

    def close(self) -> None:
        if self._own:
            self.con.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _row_to_turn(r: sqlite3.Row) -> Turn:
    return Turn(ord=r["ord"], question=r["question"], normalized=r["normalized"],
                reframed=r["reframed"], mentions=json.loads(r["mentions"]),
                answer_summary=r["answer_summary"],
                pending=json.loads(r["pending"]) if r["pending"] else None,
                resolved_by=r["resolved_by"],
                blocked=bool(r["blocked"]),
                block_stage=r["block_stage"], asked_at=r["asked_at"])


def render_history(turns: list[Turn]) -> str:
    """The history block the gate prompt embeds. Empty string when there is none, so the
    first turn of a conversation costs no extra tokens."""
    if not turns:
        return ""
    return "\n\n".join(t.as_prompt_line() for t in turns)
