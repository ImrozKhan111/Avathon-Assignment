"""Shared fixtures. The whole suite is offline and deterministic — it runs in seconds with no
network and no API key, which is the point: the deterministic core is what makes the system
golden-testable at all."""
import os
import sqlite3
import pytest

from triage import db


@pytest.fixture(scope="session", autouse=True)
def _ensure_db():
    if not os.path.exists(db.DB_PATH):
        from data.generate import main
        main()


@pytest.fixture()
def con():
    c = db.connect()
    yield c
    c.close()


def norm_sql(s: str) -> str:
    return " ".join(s.split())
