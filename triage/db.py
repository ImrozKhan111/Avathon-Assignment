"""SQLite access — connection, query, and the EXPLAIN dry-run (validation layer 4)."""
from __future__ import annotations
import os
import sqlite3

from .errors import AgentError

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(HERE, "data", "supply_qa.db")


def connect(check_same_thread: bool = True) -> sqlite3.Connection:
    """`check_same_thread=False` is for the ONE long-lived reader shared across the DAG
    executor's threads — the retriever, which holds a prebuilt LSA index that would be far
    too expensive to rebuild per thread. Callers that opt out must serialise their own
    access (the executor holds a lock); every per-node connection keeps the default."""
    if not os.path.exists(DB_PATH):
        raise AgentError(f"database missing at {DB_PATH} — run `python -m data.ingest` first")
    con = sqlite3.connect(DB_PATH, check_same_thread=check_same_thread)
    con.row_factory = sqlite3.Row
    return con


def explain(sql: str, params: list, con: sqlite3.Connection | None = None) -> list[str]:
    """Layer 4: dry-run. Compiles but won't run ⇒ a structural bug ⇒ fail loudly. Returns the
    query-plan lines (also handy evidence that the query is sane)."""
    own = con is None
    con = con or connect()
    try:
        rows = con.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
        return [r[-1] for r in rows]
    finally:
        if own:
            con.close()


def run(sql: str, params: list, con: sqlite3.Connection | None = None) -> list[dict]:
    own = con is None
    con = con or connect()
    try:
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        if own:
            con.close()
