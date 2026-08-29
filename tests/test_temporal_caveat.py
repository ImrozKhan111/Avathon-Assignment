"""An answer whose halves come from different decades has to say so.

THE DEFECT. The two sources are on unrelated clocks. Every supply agreement in this corpus
was filed 2001–2006; the shortage feed does not begin until 2012, six years after the newest
contract. So "Hospira has 195 shortages and its contract says X about termination" joins a
2026 fact to a document that predates the entire feed. It is fluent, sourced, and quietly
wrong if read as the contract governing that shortage.

The note is DETERMINISTIC and appended after substitution, for the same reason figures are
substituted rather than written: the parts that must be true are not the model's to forget.
"""
import pytest

from triage.core import db
from triage.serve.synthesizer import temporal_caveat


@pytest.fixture()
def con():
    return db.connect()


def _docs(con, doc_type, n=2):
    return [{"doc_id": r[0]} for r in con.execute(
        "SELECT doc_id FROM documents WHERE doc_type = ? AND file_date IS NOT NULL LIMIT ?",
        (doc_type, n))]


def test_the_corpus_really_does_have_this_problem(con):
    """Pinned as data, not prose. If a future corpus closes the gap this test fails and the
    caveat can go — which is the right way round."""
    newest_contract = con.execute(
        "SELECT MAX(file_date) FROM documents WHERE doc_type='supply_agreement'").fetchone()[0]
    first_shortage = con.execute("SELECT MIN(initial_posting_date) FROM shortages").fetchone()[0]
    assert newest_contract < first_shortage, "the clocks now overlap; revisit the caveat"


def test_a_cross_source_answer_citing_a_contract_is_warned(con):
    note = temporal_caveat(con, {"top_firms": [{"n": 1}]}, _docs(con, "supply_agreement"))
    assert "Note on dates" in note
    assert "not as the terms governing the events counted here" in note


def test_risk_factors_do_not_trigger_it(con):
    """They run 2012–2025 and overlap the feeds, so there is nothing to warn about. A caveat
    on every answer would be noise, and noise is how a real warning stops being read."""
    assert temporal_caveat(con, {"t": [{"n": 1}]}, _docs(con, "risk_factors")) == ""


def test_a_numbers_only_answer_is_not_warned(con):
    assert temporal_caveat(con, {"t": [{"n": 1}]}, []) == ""


def test_a_documents_only_answer_is_not_warned(con):
    """Nothing is being joined across clocks — the passages are the whole answer."""
    assert temporal_caveat(con, {}, _docs(con, "supply_agreement")) == ""


def test_citations_without_a_resolvable_document_say_nothing(con):
    """Silence beats a warning built on a date we could not find."""
    assert temporal_caveat(con, {"t": [{"n": 1}]}, [{"doc_id": "NOPE"}]) == ""
    assert temporal_caveat(con, {"t": [{"n": 1}]}, [{"chunk_id": "x"}]) == ""


def test_the_note_names_both_ranges_rather_than_being_generic(con):
    """A caveat that does not say WHICH decades is advice, not evidence."""
    note = temporal_caveat(con, {"t": [{"n": 1}]}, _docs(con, "supply_agreement"))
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
