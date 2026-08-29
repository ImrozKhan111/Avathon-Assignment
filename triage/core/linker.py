"""Query-time entity linking — surface mentions to firm ids, once, before anything is planned.

Distinct from `resolver.py` next door, which runs at INGEST and goes the other direction: it
clusters the 1,777 surface forms the feeds published into 1,440 firms and derives the
`match_tokens` this module matches against. This one runs per question.

The gate reports MENTIONS: the strings a person wrote. This turns them into ids, and it runs
in exactly one place for two reasons. The obvious one is that resolution used to happen
inside each SQL node, on text the PLANNER had rewritten — which works only while the planner
happens to preserve the surface string. The load-bearing one is that this is the last point
where asking the user is still cheap: "Pfizer" is a real registrant AND the distinguishing
token of four subsidiaries, and picking wrong produces a confident answer about the wrong
company. One question here beats a whole pipeline spent on something misleading.

MATCHING — weighted tokens, matched in stages, each match BURNING both tokens.

Weight, not count. Two tokens agreeing is not one fact: matching "hospira" is strong evidence
and matching "pharmaceuticals" is nearly none. So each token carries

    weight(t) = len(t) * idf(t)

IDF over the firm-name corpus itself, so the vocabulary is derived rather than listed — the
same principle the retrieval index and the metric matcher already follow. "Inc" and
"pharmaceuticals" collapse toward zero automatically, and a hand-written stopword list
(which would encode an assumption about WHICH industry) is unnecessary.

Stages, strongest first, each consuming what it matches:

    1. EXACT      identical tokens.                             full credit
    2. SHORTHAND  prefix ("pharma"/"pharmaceuticals") or an
                  initialism ("GSK"/"glaxo smith kline").       slight penalty
    3. FUZZY      edit distance, tokens longer than 4 only.     penalty scaled by similarity

Burning is what makes the cascade honest. Without it one strong firm token could be claimed
twice — once exactly and again as a fuzzy neighbour of a second mention token — and a firm
would score above 1.0 for agreeing on one word. Consuming a token at the strongest stage that
claims it means every token is counted once, at its best explanation.

The 4-character floor on fuzzy matching is not arbitrary: below it, edit distance stops
discriminating. "Teva" and "Deva" are one edit apart and are different companies.
"""
from __future__ import annotations
import math
import re
from dataclasses import dataclass, field

# Decides when to ASK the user, never what to answer. Scored by eval/run_entities.py --sweep
# rather than chosen.
MIN_CONFIDENCE = 0.5
MAX_CANDIDATES = 5

SHORTHAND_PENALTY = 0.85     # an abbreviation is good evidence, not proof
FUZZY_PENALTY = 0.7          # a near-miss is weaker still, and scales with similarity
MIN_PREFIX = 3               # "ab" prefixes far too much to mean anything
FUZZY_MIN_LEN = 5            # strictly longer than 4: "Teva"/"Deva" must not fuzzy-match
FUZZY_MIN_SIM = 0.75         # below this, two long tokens are simply different words

# ---- blocking -----------------------------------------------------------------------------
# Scoring every firm against every mention is O(corpus), and it dies quietly as the corpus
# grows: 1,440 firms is 19 ms, 500,000 is ~7 s, 5,000,000 is over a minute — per mention, on
# the critical path of every question. So candidates are GENERATED before they are scored.
#
# The index must be a superset of everything that could score above zero, which is why there
# are three: exact and prefix matches share whole tokens, typos share character trigrams but
# not tokens, and an initialism ("GSK" for "glaxo smith kline") shares neither.
#
# Blocking changes how MANY firms are considered, never how one is judged — every surviving
# candidate still goes through the full staged cascade below.
TRIGRAM_MIN_SHARED = 2       # one shared trigram is noise at any corpus size
BLOCK_TOKEN_DF = 0.05        # a token in >5% of firms selects too much to be a block
MAX_CANDIDATES_SCORED = 400  # ranked by how much they share, so the cut is not arbitrary

# Applied when the mention's HEAVIEST token — the one carrying its identity — matched
# nothing. "Zzzzyx Laboratories" agrees with `international laboratories llc` only on the
# industry word, and the union ratio alone rated that 0.53: enough to resolve silently. The
# name someone actually typed going unmatched is not a scoring shortfall to be averaged away,
# it is the mention failing to identify anything.
HEAD_UNMATCHED_PENALTY = 0.5

# How much an unmatched mention token counts when the firm's own tokens were ALL matched.
# At 1.0 (no discount) adding true information makes a match worse — "Baxter Healthcare
# Corporation of Deerfield Illinois" fell from 1.00 to 0.25 and became a question for a
# person. At 0.0 a one-token firm name matches anything containing it, and "Pfizer
# Manufacturing" resolves to bare `pfizer` over `pfizer manufacturing deutschland gmbh`.
# 0.65 is the largest discount that keeps both right; swept in eval/run_entities.py.
EXTRA_CONTEXT_WEIGHT = 0.65


def _tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", (s or "").lower()) if t]


# ---------------------------------------------------------------- weights
_idf_cache: dict[str, float] | None = None
_default_idf: float = 1.0


def token_idf(con) -> dict[str, float]:
    """IDF over `firms.name` — the FULL names, not `match_tokens`.

    This distinction is not a detail; getting it wrong inverts the metric. `match_tokens` has
    already been IDF-filtered at ingest, per cluster, so the commonest words were DELETED
    from it: across 1,440 firms, "inc" appears in 589 names and in 0 match_tokens, and
    "pharmaceuticals" in 170 names and 0 match_tokens. Computing IDF over match_tokens
    therefore gives those tokens df=0, and the "unseen means distinctive" rule below then
    scores the most boilerplate words in the corpus as MAXIMALLY distinctive — precisely
    backwards. Over full names, "inc" scores 1.89 and "hospira" 7.17, which is the ordering
    the metric is supposed to express.

    Matching still happens against `match_tokens`; only the weighting comes from here.
    Unseen tokens keep the maximum IDF, and over an unfiltered corpus that is now honest: a
    word appearing in no firm name really is distinctive, which is what lets a typo score as
    a near-miss rather than as agreement on nothing.

    Cached — 1,440 firms is cheap once and wasteful per mention.
    """
    global _idf_cache, _default_idf
    if _idf_cache is not None:
        return _idf_cache
    names = [r[0] for r in con.execute("SELECT name FROM firms")]
    n = len(names) or 1
    df: dict[str, int] = {}
    for name in names:
        for t in set(_tokens(name)):
            df[t] = df.get(t, 0) + 1
    _idf_cache = {t: math.log(n / (1 + c)) + 1.0 for t, c in df.items()}
    _default_idf = math.log(n / 1.0) + 1.0
    return _idf_cache


def weight(token: str, idf: dict[str, float]) -> float:
    """IDF, modulated by length — sqrt, not linear.

    Length matters: a long rare token is stronger evidence than a short rare one, because
    short strings collide by accident. But linear length let it DOMINATE, and a long common
    word outweighed a short rare one — "laboratories" (12 chars, everywhere) beat "zzzzyx"
    (6 chars, unique), so "Zzzzyx Laboratories" resolved to a real firm on the strength of
    the word they share. Under sqrt, distinctiveness leads and length only breaks ties."""
    return math.sqrt(len(token)) * idf.get(token, _default_idf)


# ---------------------------------------------------------------- stage predicates
def is_prefix_shorthand(a: str, b: str) -> bool:
    """One token abbreviates the other by truncation: pharma / pharmaceuticals."""
    lo, hi = (a, b) if len(a) <= len(b) else (b, a)
    return len(lo) >= MIN_PREFIX and lo != hi and hi.startswith(lo)


def initials_of(tokens: list[str]) -> str:
    return "".join(t[0] for t in tokens if t)


_LEV_CAP = 4


def levenshtein(a: str, b: str, cap: int = _LEV_CAP) -> int:
    """Damerau-Levenshtein (optimal string alignment), with an early exit once every cell in
    a row exceeds `cap` — most pairs are unrelated and there is no reason to finish computing
    how unrelated.

    Adjacent TRANSPOSITION costs 1, not 2. That distinction decides real cases: "Hospria" for
    "Hospira" is the single most common way a name is mistyped, and under plain Levenshtein
    it costs two edits, which drops a 7-character token to 0.71 similarity — below the
    threshold, so the commonest typo of all fails to match while rarer ones succeed."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = prev[j - 1] + (ca != cb)
            best = min(prev[j] + 1, cur[j - 1] + 1, cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, prev2[j - 2] + 1)
            cur.append(best)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[-1]


def edit_similarity(a: str, b: str) -> float:
    """0.0 when the cap was exceeded — NOT `1 - cap/len`. `levenshtein` returns `cap + 1` as
    a sentinel meaning "at least this far", and treating that sentinel as a measurement made
    long unrelated tokens look SIMILAR: "hospria" against a 36-character firm name bailed at
    the cap and scored 0.86, because 5 edits over 36 characters reads as a near-miss. The
    early exit is a speed trick; its output is not a distance."""
    d = levenshtein(a, b)
    if d > _LEV_CAP:
        return 0.0
    longest = max(len(a), len(b)) or 1
    return max(0.0, 1.0 - d / longest)


# ---------------------------------------------------------------- the cascade
ALL_STAGES = ("exact", "initialism", "shorthand", "fuzzy")
EXACT_ONLY = ("exact",)


def match_score(mention_tokens: list[str], firm_tokens: list[str],
                idf: dict[str, float],
                stages: tuple[str, ...] = ALL_STAGES) -> tuple[float, list[tuple[str, str, str]]]:
    """Returns (score in 0..1, [(stage, mention_token, firm_token)]).

    Normalised by the total weight of BOTH sides, so the score is symmetric: a mention vaguer
    than the firm name ("Pfizer" vs `pfizer global supply`) and one more specific than it
    ("Pfizer Ireland" vs `pfizer`) are penalised alike. Both are equally likely to be the
    wrong pick, and only the user can say which was meant.
    """
    m_left, f_left = list(mention_tokens), list(firm_tokens)
    # Either side being empty means there is nothing to compare, not a zero-weight match:
    # the old guard only checked total weight, so an empty MENTION against a real firm got
    # past it and then crashed picking a head token out of nothing.
    if not m_left or not f_left:
        return 0.0, []
    total = sum(weight(t, idf) for t in m_left) + sum(weight(t, idf) for t in f_left)
    if total == 0:
        return 0.0, []
    earned = 0.0
    how: list[tuple[str, str, str]] = []

    # ---- stage 1: exact. Both sides burn; credit is the pair's full weight.
    for t in list(m_left):
        if t in f_left:
            earned += weight(t, idf) * 2
            m_left.remove(t)
            f_left.remove(t)
            how.append(("exact", t, t))

    # ---- stage 2: initialisms, before prefixes — an initialism consumes SEVERAL firm
    # tokens at once, so letting a prefix claim one of them first would strand the rest.
    for t in ("initialism" in stages) and list(m_left) or []:
        if len(t) < 2 or len(f_left) < 2:
            continue
        if t == initials_of(f_left):
            claimed = list(f_left)
            earned += 2 * min(weight(t, idf),
                              sum(weight(x, idf) for x in claimed)) * SHORTHAND_PENALTY
            m_left.remove(t)
            f_left.clear()
            how.append(("initialism", t, " ".join(claimed)))
            break

    # ---- stage 2b: prefix shorthand
    for t in ("shorthand" in stages) and list(m_left) or []:
        hit = next((f for f in f_left if is_prefix_shorthand(t, f)), None)
        if hit:
            # The WEAKER of the pair, doubled — never the sum. Crediting the sum let a
            # throwaway token claim a distinctive one: "pharma" is a prefix of
            # "pharmalucence", and paying out pharmalucence's weight for that match made
            # "Hikma Pharma" resolve to Pharmalucence with hikma matching nothing at all.
            earned += 2 * min(weight(t, idf), weight(hit, idf)) * SHORTHAND_PENALTY
            m_left.remove(t)
            f_left.remove(hit)
            how.append(("shorthand", t, hit))

    # ---- stage 3: fuzzy, long tokens only, credit scaled by how close it actually is
    for t in ("fuzzy" in stages) and list(m_left) or []:
        if len(t) < FUZZY_MIN_LEN:
            continue
        best, best_sim = None, 0.0
        for f in f_left:
            if len(f) < FUZZY_MIN_LEN:
                continue
            sim = edit_similarity(t, f)
            if sim > best_sim:
                best, best_sim = f, sim
        if best and best_sim >= FUZZY_MIN_SIM:
            earned += 2 * min(weight(t, idf), weight(best, idf)) * FUZZY_PENALTY * best_sim
            m_left.remove(t)
            f_left.remove(best)
            how.append(("fuzzy", t, best))

    # If every one of the firm's identifying tokens matched EXACTLY, extra mention tokens
    # are qualification rather than disagreement, and must not count against the match.
    #
    # `match_tokens` are the distinguishing tokens the ingest resolver derived, so covering
    # all of them means the mention names that firm — "Baxter Healthcare Corporation of
    # Deerfield Illinois" says everything "Baxter Healthcare" says and more. Without this,
    # the unmatched city and state inflate the denominator and the score falls from 1.00 to
    # 0.25, so adding true information turns a resolved match into a question for a person.
    #
    # It stays safe because coverage is measured on the FIRM side: "Zzzzyx Laboratories"
    # covers half of `international laboratories` and "Acme Widgets" none of `global widget`,
    # so neither qualifies.
    matched_firm = {b for st, _a, b in how if st == "exact"}
    fully_covered = bool(firm_tokens) and matched_firm >= set(firm_tokens)
    if fully_covered:
        # DISCOUNTED, not erased. Zeroing them made any firm whose match_tokens is a single
        # token score a perfect 1.00 from any mention containing that token, so "Hospira Lake
        # Forest" tied `forest laboratories` against `hospira lake forest`, and "Pfizer
        # Manufacturing" tied bare `pfizer` against `pfizer manufacturing deutschland`.
        # Extra tokens are weak evidence against a match, not no evidence: a mention that
        # says more than the firm name still might mean a more specific firm.
        m_unmatched = sum(weight(t, idf) for t in m_left)
        total = max(total - m_unmatched * (1 - EXTRA_CONTEXT_WEIGHT), 1e-9)

    score = min(1.0, earned / total)

    # Did the token that carries the mention's identity match anything at all?
    #
    # The head is simply the heaviest token — the same `weight` used for scoring, not a
    # second ranking. This briefly WAS a second ranking (IDF alone), added because
    # "laboratories" was outranking "zzzzyx" and the identity token was going unmatched
    # unnoticed. That turned out to be a symptom of IDF being computed over the wrong corpus,
    # not of length being the wrong tiebreak. With IDF taken from full firm names, both
    # rankings pick the same head on every case in the eval, so the second one was deleted:
    # one definition of what a token is worth, used everywhere.
    # Skipped when the firm was fully covered: its identity IS matched, so whatever heavy
    # token is left over is a qualifier, not the name. Without this the rule picks "illinois"
    # — an unknown word, and therefore maximum IDF — as the head of "Baxter Healthcare
    # Corporation of Deerfield Illinois" and halves a match that is exactly right.
    matched = {a for _stage, a, _b in how}
    head = max(mention_tokens, key=lambda t: weight(t, idf))
    if head not in matched and not fully_covered:
        score *= HEAD_UNMATCHED_PENALTY
        how.append(("head-unmatched", head, ""))
    return score, how


# ---------------------------------------------------------------- results
@dataclass
class Candidate:
    firm_id: str
    name: str
    match_tokens: str
    score: float
    how: list[tuple[str, str, str]] = field(default_factory=list)


@dataclass
class Mention:
    surface: str
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None

    @property
    def status(self) -> str:
        """`resolved` | `unmatched` | `ambiguous` | `low_confidence`.

        Ambiguity is parameter-free on purpose: a TIE at the top score, not a margin someone
        chose. If two firms match a mention exactly as well, no threshold makes one right.
        """
        if not self.candidates:
            return "unmatched"
        top = self.candidates[0].score
        if len(self.candidates) > 1 and abs(self.candidates[1].score - top) < 1e-9:
            return "ambiguous"
        if top < MIN_CONFIDENCE:
            return "low_confidence"
        return "resolved"


@dataclass
class Resolution:
    mentions: list[Mention] = field(default_factory=list)

    @classmethod
    def chosen(cls, surface: str, firm_id: str, name: str) -> "Resolution":
        """A resolution the USER made, not the matcher.

        Score 1.0 and a single candidate, because that is the truth of it: a person picked
        this firm, so there is no ambiguity left to represent and nothing downstream should
        treat it as a guess. The `how` trace records who decided, so a link that turns out
        wrong can be traced to the answer rather than to the matcher.
        """
        return cls(mentions=[Mention(surface=surface, candidates=[
            Candidate(firm_id=firm_id, name=name, match_tokens=name, score=1.0,
                      how=[("user", "clarification", "chosen from the offered options")])])])

    def resolved(self) -> list[tuple[str, str]]:
        """(firm_id, surface) — the handoff shape the SQL agent expects."""
        return [(m.best.firm_id, m.surface) for m in self.mentions
                if m.status == "resolved" and m.best]

    def needs_user(self) -> list[Mention]:
        return [m for m in self.mentions if m.status != "resolved"]

    def as_trace(self) -> dict:
        return {"mentions": [
            {"surface": m.surface, "status": m.status,
             "best": m.best.firm_id if m.best else None,
             "score": round(m.best.score, 3) if m.best else 0.0,
             "how": [f"{st}:{a}~{b}" for st, a, b in (m.best.how if m.best else [])],
             "candidates": [c.firm_id for c in m.candidates[:MAX_CANDIDATES]]}
            for m in self.mentions]}


def _firm_rows(con):
    return con.execute(
        "SELECT firm_id, name, match_tokens FROM firms "
        "WHERE match_tokens IS NOT NULL AND match_tokens != ''").fetchall()


def trigrams(token: str) -> set[str]:
    padded = f"  {token} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


@dataclass
class FirmIndex:
    """Inverted indexes over the firm corpus, built once per process."""

    rows: list[tuple[str, str, str]] = field(default_factory=list)
    by_token: dict[str, set[int]] = field(default_factory=dict)
    by_trigram: dict[str, set[int]] = field(default_factory=dict)
    by_initials: dict[str, set[int]] = field(default_factory=dict)
    selective: dict[str, set[int]] = field(default_factory=dict)

    @classmethod
    def build(cls, con) -> "FirmIndex":
        rows = [(r[0], r[1], r[2]) for r in _firm_rows(con)]
        idx = cls(rows=rows)
        n = len(rows) or 1
        for i, (_fid, _name, toks) in enumerate(rows):
            tokens = _tokens(toks)
            for t in set(tokens):
                idx.by_token.setdefault(t, set()).add(i)
                if len(t) >= FUZZY_MIN_LEN:
                    for g in trigrams(t):
                        idx.by_trigram.setdefault(g, set()).add(i)
            if len(tokens) >= 2:
                idx.by_initials.setdefault(initials_of(tokens), set()).add(i)
        # Tokens rare enough to be worth blocking on. A token in half the corpus selects half
        # the corpus, which is not a block — and being low-IDF it was never going to be the
        # evidence that decided the match anyway.
        idx.selective = {t: posting for t, posting in idx.by_token.items()
                         if len(posting) / n <= BLOCK_TOKEN_DF}
        return idx

    def candidates(self, mention_tokens: list[str]) -> list[int]:
        """Firm rows worth scoring, ranked by how much they share with the mention."""
        hits: dict[int, float] = {}
        for t in set(mention_tokens):
            for i in self.selective.get(t, ()):                       # exact
                hits[i] = hits.get(i, 0.0) + 2.0
            for other, posting in self.selective.items():             # prefix shorthand
                if is_prefix_shorthand(t, other):
                    for i in posting:
                        hits[i] = hits.get(i, 0.0) + 1.0
            for i in self.by_initials.get(t, ()):                     # initialism
                hits[i] = hits.get(i, 0.0) + 1.5
            if len(t) >= FUZZY_MIN_LEN:                               # typo
                shared: dict[int, int] = {}
                for g in trigrams(t):
                    for i in self.by_trigram.get(g, ()):
                        shared[i] = shared.get(i, 0) + 1
                for i, c in shared.items():
                    if c >= TRIGRAM_MIN_SHARED:
                        hits[i] = hits.get(i, 0.0) + c / 10.0

        if not hits:
            # Every token was too common to block on. Fall back to the least common one
            # rather than scanning everything or returning nothing.
            known = [t for t in mention_tokens if t in self.by_token]
            if not known:
                return []
            rarest = min(known, key=lambda t: len(self.by_token[t]))
            return sorted(self.by_token[rarest])[:MAX_CANDIDATES_SCORED]

        return [i for i, _s in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))
                ][:MAX_CANDIDATES_SCORED]


_index_cache: FirmIndex | None = None


def firm_index(con) -> FirmIndex:
    global _index_cache
    if _index_cache is None:
        _index_cache = FirmIndex.build(con)
    return _index_cache


def resolve_one(con, surface: str,
                stages: tuple[str, ...] = ALL_STAGES) -> Mention:
    """`stages` restricts which matching passes may fire.

    The two call sites face different populations, and that turned out to matter more than
    any threshold. A USER typing a question abbreviates and mistypes — "Hospira" for
    "Hospira, Inc., a Pfizer Company", "Hospria" for "Hospira" — so shorthand and fuzzy earn
    their place. A DOCUMENT writes company names in full and has no reason to abbreviate to
    a three-letter prefix, so those same passes fire only on coincidence:

        Dow      -> Downing Labs      shorthand   "dow" is a prefix of "downing"
        DEA      -> A.P. Deauville    shorthand   DEA is a regulator, not a supplier
        Micron   -> Micro Labs        shorthand
        Patheon  -> Matheson, Inc.    fuzzy       Patheon is a real contract manufacturer
        SeraCare -> DermaCare, Inc.   fuzzy

    Score cannot separate those from the real ones — `Dow` scores 0.708 and `Baxter` 0.699 —
    but the STAGE separates them perfectly: every correct document link came from `exact`
    and every wrong one from `shorthand` or `fuzzy`.
    """
    idf = token_idf(con)
    mt = _tokens(surface)
    if not mt:
        return Mention(surface=surface)
    index = firm_index(con)
    cands: list[Candidate] = []
    for i in index.candidates(mt):
        fid, name, toks = index.rows[i]
        s, how = match_score(mt, _tokens(toks), idf, stages)
        if s > 0:
            cands.append(Candidate(fid, name, toks, s, how))
    # Deterministic: score, then the shorter (more general) name, then id — so the same
    # mention always yields the same candidate order in a trace.
    cands.sort(key=lambda c: (-c.score, len(c.match_tokens), c.firm_id))
    return Mention(surface=surface, candidates=cands[:MAX_CANDIDATES])


def resolve(con, mentions: list[str]) -> Resolution:
    return Resolution(mentions=[resolve_one(con, s) for s in mentions if s and s.strip()])


def clarification_for(m: Mention) -> tuple[str, list[dict]]:
    """The question to put to the user, and the options behind it."""
    if m.status == "unmatched":
        return (f'No firm in this data matches "{m.surface}". Which company did you mean?', [])
    options = [{"firm_id": c.firm_id, "name": c.name, "score": round(c.score, 3)}
               for c in m.candidates[:MAX_CANDIDATES]]
    if m.status == "ambiguous":
        return (f'"{m.surface}" matches more than one firm equally well. '
                f"Which did you mean?", options)
    return (f'"{m.surface}" is not a close match for any firm in this data. '
            f"Did you mean one of these?", options)
