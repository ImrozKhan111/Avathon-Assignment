"""An answer whose halves come from different decades has to say so.

THE DEFECT. Two sources can be on unrelated clocks. This corpus once held EX-10 supply
agreements filed 2001–2006, six years before the shortage feed begins, so "Hospira has 195
shortages and its contract says X about termination" joined a 2026 fact to a document that
predated the entire feed — fluent, sourced, and quietly wrong.

Those documents have been removed and the guard no longer fires on the real corpus, which is
why most of these tests build the condition explicitly rather than reading it out of the
database. The guard stays because the failure is a property of joining sources, not of that
one corpus: the next document set added here could reintroduce it silently, and this is what
would catch it.

The note is DETERMINISTIC and appended after substitution, for the same reason figures are
substituted rather than written: the parts that must be true are not the model's to forget.
"""
import pytest

from triage.core import db
from triage.serve.synthesizer import temporal_caveat


@pytest.fixture()
def con():
    return db.connect()


@pytest.fixture()
def stale():
    """A miniature corpus whose documents all predate the feeds, which is the condition the
    guard exists for. Built here rather than read from the database so the test says what it
    is testing, and so removing a document set cannot silently retire the guard."""
    import sqlite3
    c = sqlite3.connect(":memory:")
    c.executescript("""
        CREATE TABLE documents (doc_id TEXT, file_date TEXT);
        CREATE TABLE shortages (initial_posting_date TEXT);
        CREATE TABLE recalls   (recall_initiation_date TEXT);
        INSERT INTO documents VALUES ('OLD-1', '2003-04-01'), ('OLD-2', '2006-03-10'),
                                     ('NEW-1', '2024-02-20');
        INSERT INTO shortages VALUES ('2012-01-01');
        INSERT INTO recalls   VALUES ('2012-06-02');""")
    return c


def _docs(con, doc_type, n=2):
    return [{"doc_id": r[0]} for r in con.execute(
        "SELECT doc_id FROM documents WHERE doc_type = ? AND file_date IS NOT NULL LIMIT ?",
        (doc_type, n))]


def test_the_real_corpus_no_longer_has_this_problem(con):
    """Pinned as data, not prose. The agreements that predated the feeds are gone; if a
    future document set reintroduces the gap, this is what says so."""
    newest_doc = con.execute("SELECT MAX(file_date) FROM documents").fetchone()[0]
    first_row = con.execute("SELECT MIN(initial_posting_date) FROM shortages").fetchone()[0]
    assert newest_doc >= first_row, "documents predate the feeds again; the caveat now fires"


def test_a_cross_source_answer_citing_only_old_documents_is_warned(stale):
    note = temporal_caveat(stale, {"top_firms": [{"n": 1}]},
                           [{"doc_id": "OLD-1"}, {"doc_id": "OLD-2"}])
    assert "Note on dates" in note
    assert "not as the terms governing the events counted here" in note


def test_one_current_document_among_them_is_enough_to_stay_silent(stale):
    """The guard asks whether the answer rests ENTIRELY on documents that predate the rows.
    A single overlapping citation means the reader has something contemporaneous to go on."""
    assert temporal_caveat(stale, {"t": [{"n": 1}]},
                           [{"doc_id": "OLD-1"}, {"doc_id": "NEW-1"}]) == ""


def test_current_documents_do_not_trigger_it(con):
    """The real corpus overlaps the feeds, so there is nothing to warn about. A caveat on
    every answer would be noise, and noise is how a real warning stops being read."""
    assert temporal_caveat(con, {"t": [{"n": 1}]}, _docs(con, "risk_factors")) == ""


def test_a_numbers_only_answer_is_not_warned(con):
    assert temporal_caveat(con, {"t": [{"n": 1}]}, []) == ""


def test_a_documents_only_answer_is_not_warned(stale):
    """Nothing is being joined across clocks — the passages are the whole answer."""
    assert temporal_caveat(stale, {}, [{"doc_id": "OLD-1"}]) == ""


def test_citations_without_a_resolvable_document_say_nothing(con):
    """Silence beats a warning built on a date we could not find."""
    assert temporal_caveat(con, {"t": [{"n": 1}]}, [{"doc_id": "NOPE"}]) == ""
    assert temporal_caveat(con, {"t": [{"n": 1}]}, [{"chunk_id": "x"}]) == ""


def test_the_note_names_both_ranges_rather_than_being_generic(stale):
    """A caveat that does not say WHICH decades is advice, not evidence."""
    note = temporal_caveat(stale, {"t": [{"n": 1}]},
                           [{"doc_id": "OLD-1"}, {"doc_id": "OLD-2"}])
    import re
    assert len(re.findall(r"\b(19|20)\d{2}\b", note)) >= 2


# ---------------------------------------------------------------- the partial final year
def test_a_table_ranking_the_partial_year_is_warned(con):
    """"There were more recalls in 2025 than 2026" is true of the rows and false about the
    world — 2026 holds about eight months. `recall_year` is a first-class dimension, so this
    is a question the catalogue invites rather than an edge case."""
    from triage.serve.synthesizer import partial_year_caveat
    latest = con.execute("SELECT MAX(recall_initiation_date) FROM recalls").fetchone()[0][:4]
    note = partial_year_caveat(con, {"t": [{"recall_year": "2025", "recall_count": 778},
                                           {"recall_year": latest, "recall_count": 457}]})
    assert f"Note on {latest}" in note and "partial year" in note


def test_full_years_alone_are_not_warned(con):
    from triage.serve.synthesizer import partial_year_caveat
    assert partial_year_caveat(con, {"t": [{"recall_year": "2023", "recall_count": 900},
                                           {"recall_year": "2024", "recall_count": 950}]}) == ""


def test_a_table_with_no_year_column_is_not_warned(con):
    from triage.serve.synthesizer import partial_year_caveat
    assert partial_year_caveat(con, {"t": [{"firm": "Hospira", "recall_count": 161}]}) == ""


def test_the_snapshot_really_does_cut_mid_year(con):
    """Pinned as data. A future snapshot taken on 31 December would make this caveat wrong,
    and this test is what would say so."""
    for table, col in (("shortages", "initial_posting_date"),
                       ("recalls", "recall_initiation_date")):
        assert con.execute(f"SELECT MAX({col}) FROM {table}").fetchone()[0][5:] < "12-31"
