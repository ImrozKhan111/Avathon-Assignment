"""Query-time entity linking — weighted tokens, staged matching, burned as they match.

The linker is the only node with no model in it, so unlike the agents its behaviour can be
pinned exactly. What matters most here is not that the right firm wins, but that the WRONG
firm loses loudly enough to trigger a question: a mention resolved silently to the wrong
company produces a fluent, well-cited, confidently wrong answer, and nothing downstream can
detect it.

Scoring quality lives in `eval/run_entities.py` (which also sweeps MIN_CONFIDENCE). These
pin the mechanics that eval depends on.
"""
import math

import pytest

from triage.entities import linker
from triage.entities.linker import (edit_similarity, initials_of, is_prefix_shorthand,
                                    levenshtein, match_score, resolve, token_idf, weight)


# ---------------------------------------------------------------- weights
def test_idf_comes_from_full_names_not_match_tokens(con):
    """The bug that inverted the whole metric. `match_tokens` is already IDF-filtered at
    ingest, so the COMMONEST words were deleted from it — "inc" appears in 589 of 1,440
    names and 0 match_tokens. Computing IDF there gives them df=0, and the unseen-means-
    distinctive rule then scores the most boilerplate words in the corpus as maximally
    distinctive: exactly backwards."""
    idf = token_idf(con)
    assert idf["inc"] < idf["pharmaceuticals"] < idf["hospira"]
    assert idf["inc"] < 3.0                      # boilerplate, not a name


def test_an_unseen_token_is_treated_as_distinctive(con):
    """Now that the corpus is unfiltered this is honest: a word in no firm name really is
    distinctive, which is what lets a typo score as a near-miss rather than as agreement."""
    idf = token_idf(con)
    assert weight("zzzzyx", idf) > weight("inc", idf)


def test_weight_uses_sqrt_length_so_distinctiveness_leads(con):
    """Linear length let a long common word outrank a short rare one, and "Zzzzyx
    Laboratories" resolved on the word they share."""
    idf = token_idf(con)
    assert weight("zzzzyx", idf) > weight("laboratories", idf)


# ---------------------------------------------------------------- stage predicates
def test_prefix_shorthand_needs_a_real_prefix():
    assert is_prefix_shorthand("pharma", "pharmaceuticals")
    assert is_prefix_shorthand("pharmaceuticals", "pharma")      # symmetric
    assert not is_prefix_shorthand("ab", "abbott")               # too short to mean anything
    assert not is_prefix_shorthand("teva", "teva")               # identical is stage 1's job
    assert not is_prefix_shorthand("kabi", "fresenius")


def test_initialisms():
    assert initials_of(["glaxo", "smith", "kline"]) == "gsk"
    assert initials_of([]) == ""


def test_transposition_costs_one_edit_not_two():
    """Damerau, not plain Levenshtein. Transposition is the commonest mistyping of a name,
    and at two edits a 7-character token drops below the similarity floor — so the most
    likely typo of all would fail while rarer ones succeeded."""
    assert levenshtein("hospria", "hospira") == 1
    assert edit_similarity("hospria", "hospira") > linker.FUZZY_MIN_SIM


def test_the_early_exit_cap_is_a_sentinel_not_a_distance():
    """`levenshtein` returns cap+1 meaning "at least this far". Reading that back as a real
    distance made long unrelated tokens look SIMILAR — 5 edits over 36 characters reads as
    0.86 — so a typo matched a firm sharing nothing with it."""
    assert edit_similarity("hospria", "enshishixiangnishangmaoyouxiangongsi") == 0.0


# ---------------------------------------------------------------- the cascade
def _idf(**kw):
    return kw


def test_exact_match_scores_one():
    idf = {"hospira": 5.0}
    score, how = match_score(["hospira"], ["hospira"], idf)
    assert score == pytest.approx(1.0)
    assert how == [("exact", "hospira", "hospira")]


def test_a_token_is_burned_and_cannot_be_claimed_twice():
    """Without burning, one strong firm token could be counted exactly AND again as a fuzzy
    neighbour of a second mention token, scoring a firm above 1.0 for agreeing on one word."""
    idf = {"hospira": 5.0, "hospirx": 5.0}
    score, how = match_score(["hospira", "hospirx"], ["hospira"], idf)
    stages = [st for st, _a, _b in how if st in ("exact", "fuzzy", "shorthand")]
    assert stages == ["exact"]                    # the single firm token was consumed once
    assert score < 1.0


def test_shorthand_is_credited_at_the_weaker_token_not_the_sum():
    """Crediting the sum let a throwaway token claim a distinctive one: "pharma" is a prefix
    of "pharmalucence", and paying out pharmalucence's weight made "Hikma Pharma" resolve to
    Pharmalucence with "hikma" matching nothing at all."""
    idf = {"pharma": 1.0, "pharmalucence": 9.0}
    score, _ = match_score(["pharma"], ["pharmalucence"], idf)
    assert score < 0.5


def test_fuzzy_only_applies_to_long_tokens():
    """"Teva" and "Deva" are one edit apart and are different companies. Below five
    characters edit distance stops discriminating."""
    idf = {"teva": 5.0, "deva": 5.0}
    score, how = match_score(["teva"], ["deva"], idf)
    assert not [st for st, _a, _b in how if st == "fuzzy"]
    assert score == 0.0


def test_an_unmatched_head_token_is_penalised():
    """The rule that separates "half the tokens matched, including the name" from "half the
    tokens matched, none of them the name". No symmetric coverage score can tell those
    apart — both are 50% — but only one identifies anything."""
    idf = {"zzzzyx": 8.0, "laboratories": 4.0, "international": 5.0}
    with_head, _ = match_score(["zzzzyx", "laboratories"],
                               ["zzzzyx", "international"], idf)
    without_head, how = match_score(["zzzzyx", "laboratories"],
                                    ["international", "laboratories"], idf)
    assert without_head < with_head
    assert ("head-unmatched", "zzzzyx", "") in how


def test_score_is_symmetric_between_vague_and_over_specific():
    """A mention vaguer than the firm name and one more specific than it are penalised
    alike, because both are equally likely to be the wrong pick made silently."""
    idf = {"pfizer": 6.0, "global": 3.0, "ireland": 5.0}
    vague, _ = match_score(["pfizer"], ["pfizer", "global"], idf)
    specific, _ = match_score(["pfizer", "ireland"], ["pfizer"], idf)
    assert 0 < vague < 1 and 0 < specific < 1


def test_empty_mention_scores_nothing():
    assert match_score([], ["hospira"], {"hospira": 5.0}) == (0.0, [])


# ---------------------------------------------------------------- statuses
def test_status_is_ambiguous_on_a_tie_not_on_a_margin(con):
    """Parameter-free on purpose. If two firms match exactly as well, no threshold makes one
    of them right — only the user knows."""
    m = linker.Mention("x", [linker.Candidate("a", "A", "a", 0.8),
                             linker.Candidate("b", "B", "b", 0.8)])
    assert m.status == "ambiguous"
    m2 = linker.Mention("x", [linker.Candidate("a", "A", "a", 0.8),
                              linker.Candidate("b", "B", "b", 0.79)])
    assert m2.status == "resolved"


def test_status_low_confidence_below_the_threshold():
    m = linker.Mention("x", [linker.Candidate("a", "A", "a", linker.MIN_CONFIDENCE - 0.01)])
    assert m.status == "low_confidence"


def test_status_unmatched_with_no_candidates():
    assert linker.Mention("x", []).status == "unmatched"


# ---------------------------------------------------------------- resolution results
def test_only_resolved_mentions_are_handed_downstream(con):
    """The whole safety property. An unresolved mention must never reach the SQL agent as a
    filter — it goes to the user as a question instead."""
    res = resolve(con, ["Hospira", "Zzzzyx Qqqqq"])
    assert [s for _fid, s in res.resolved()] == ["Hospira"]
    assert [m.surface for m in res.needs_user()] == ["Zzzzyx Qqqqq"]


def test_blank_mentions_are_dropped_not_resolved(con):
    assert resolve(con, ["", "   "]).mentions == []


def test_candidate_order_is_deterministic(con):
    """Two runs must produce the same option list, or a trace cannot be compared and a
    clarification's numbered options mean nothing."""
    a = [c.firm_id for c in resolve(con, ["Pfizer"]).mentions[0].candidates]
    b = [c.firm_id for c in resolve(con, ["Pfizer"]).mentions[0].candidates]
    assert a == b and len(a) > 1


def test_trace_records_how_each_match_was_made(con):
    """Which stage claimed which token. A resolution you cannot explain is one you cannot
    argue with when it is wrong."""
    how = resolve(con, ["Hospira"]).as_trace()["mentions"][0]["how"]
    assert "exact:hospira~hospira" in how


def test_clarification_offers_options_when_there_are_candidates(con):
    m = resolve(con, ["Northstar"]).mentions[0]
    q, options = linker.clarification_for(m)
    assert options and "Northstar" in q


def test_clarification_for_an_unmatched_mention_offers_nothing(con):
    m = linker.Mention("Qqqqzzz", [])
    q, options = linker.clarification_for(m)
    assert options == [] and "Qqqqzzz" in q


# ---------------------------------------------------------------- blocking
# Scoring every firm against every mention is O(corpus) and dies quietly as it grows: 1,440
# firms is 19 ms, 500,000 is ~7 s, 5,000,000 is over a minute — per mention, on the critical
# path of every question. Candidates are generated before they are scored.
#
# The index must be a SUPERSET of everything that could score above zero. These tests pin
# that superset property for each way a match can happen, because a blocking bug does not
# look like a crash — it looks like a firm that quietly stopped being findable.
def test_an_exact_token_finds_its_firm(con):
    from triage.entities.linker import firm_index, _tokens
    idx = firm_index(con)
    cands = set(idx.candidates(_tokens("Hospira")))
    ids = {idx.rows[i][0] for i in cands}
    assert "FIRM-hospira-inc" in ids


def test_a_typo_still_reaches_its_firm_through_trigrams(con):
    """The case tokens alone cannot serve: "hospria" shares no whole token with "hospira",
    so without trigram blocking the fuzzy stage would never see the candidate to score."""
    from triage.entities.linker import firm_index, _tokens
    idx = firm_index(con)
    ids = {idx.rows[i][0] for i in idx.candidates(_tokens("Hospria"))}
    assert "FIRM-hospira-inc" in ids


def test_blocking_scores_a_small_fraction_of_the_corpus(con):
    from triage.entities.linker import firm_index, _tokens
    idx = firm_index(con)
    n = len(idx.rows)
    for surface in ("Hospira", "Teva", "Fresenius Kabi"):
        assert len(idx.candidates(_tokens(surface))) < n * 0.25, surface


def test_candidate_count_is_bounded_so_cost_does_not_track_corpus_size(con):
    from triage.entities import linker
    idx = linker.firm_index(con)
    # "inc" is in 41% of names — the pathological case blocking has to survive.
    assert len(idx.candidates(["inc"])) <= linker.MAX_CANDIDATES_SCORED


def test_a_mention_of_only_common_tokens_still_returns_candidates(con):
    """Every token too common to block on must fall back to the least common one rather
    than scanning everything or returning nothing."""
    from triage.entities.linker import firm_index
    assert firm_index(con).candidates(["inc"])


def test_a_mention_matching_nothing_returns_no_candidates(con):
    from triage.entities.linker import firm_index
    assert firm_index(con).candidates(["qqqqzzzz"]) == []


def test_blocking_does_not_change_the_verdict(con):
    """Blocking changes how MANY firms are considered, never how one is judged. If this ever
    diverges, the scores in `eval/run_entities.py` stop meaning anything."""
    from triage.entities.linker import resolve
    for surface, expected in [("Hospira", "FIRM-hospira-inc"),
                              ("Teva", "FIRM-teva-pharmaceuticals"),
                              ("Hospira Lake Forest", "FIRM-hospira-inc-lake-forest")]:
        m = resolve(con, [surface]).mentions[0]
        assert m.status == "resolved" and m.best.firm_id == expected, surface


def test_trigrams_are_padded_so_word_starts_match(con):
    from triage.entities.linker import trigrams
    assert "  h" in trigrams("hospira")          # a leading trigram exists at all
    assert len(trigrams("abc")) == 4             # "  a", " ab", "abc", "bc "
