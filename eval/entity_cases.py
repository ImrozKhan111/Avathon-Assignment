"""Ground truth for the query-time entity linker.

The linker is the one node with no model in it, so this eval is free and deterministic —
and it is still an eval rather than a test, because what it measures is a JUDGEMENT CALL
about where to stop guessing. `MIN_CONFIDENCE` decides when the system asks the user instead
of picking; these cases are what makes that number defensible rather than chosen.

The four statuses it must distinguish:

  resolved        one firm is clearly the best match          -> proceed
  ambiguous       two or more tie at the top                  -> ask the user
  low_confidence  a best match exists but is a poor one       -> ask the user
  unmatched       nothing shares an identifying token         -> ask the user

Getting `ambiguous` wrong in the "resolved" direction is the expensive failure: it produces
a confident, well-formed answer about the wrong company, and nothing downstream can detect
it. Getting it wrong the other way merely annoys someone with a question.

Case shape: (surface, expected_status, expected_firm_id | None, why)
"""

ENTITY_CASES = [
    # ------------------------------------------------ typos must still find the firm
    ("Hospria", "resolved", "FIRM-hospira-inc",
     "transposition is the commonest mistyping; Damerau counts it as one edit"),
    ("Fresenious Kabi", "resolved", "FIRM-fresenius-kabi-usa-llc",
     "one exact token plus one fuzzy token"),

    # ------------------------------------------------ resolved: exact identifying token
    ("Hospira", "resolved", "FIRM-hospira-inc",
     "exact match on the derived token; the Lake Forest site is a strictly longer name"),
    ("Teva", "resolved", "FIRM-teva-pharmaceuticals",
     "exact match despite three other Teva entities existing"),
    ("Pfizer", "resolved", "FIRM-pfizer",
     "the parent is an exact match; four subsidiaries merely contain the token"),
    ("Hospira Lake Forest", "resolved", "FIRM-hospira-inc-lake-forest",
     "a more specific mention must beat the shorter parent name"),
    ("Amneal", "resolved", None, "a registrant with documents in the corpus"),
    ("Viatris", "resolved", None, "corpus registrant"),

    # ------------------------------------------------ case and punctuation must not matter
    ("HOSPIRA", "resolved", "FIRM-hospira-inc", "case folded"),
    ("Hospira, Inc.", "resolved", "FIRM-hospira-inc",
     "legal suffix present; the derived match tokens do not contain it"),

    # ------------------------------------------------ two exact tokens beat one
    # Labelled `ambiguous` under the old unweighted Jaccard, which genuinely tied these.
    # Weighted staged matching separates them correctly — two exact token matches outrank
    # one — so the label was stale, not the behaviour.
    ("Pfizer Manufacturing", "resolved", "FIRM-pfizer-manufacturing-deutschland-gmbh",
     "matching both tokens exactly must beat matching only the parent token"),

    # ------------------------------------------------ unmatched / low confidence
    ("Acme Widgets", "low_confidence", None,
     "shares a token with an unrelated registrant; must not be resolved silently"),
    # Labelled `unmatched` at first, which was wrong: "laboratories" IS a token real firms
    # carry, so a candidate genuinely exists and the honest status is that it is a poor one.
    # Both statuses stop and ask the user, which is the behaviour that actually matters —
    # hence `asks_user` in the runner, which scores the decision rather than its label.
    ("Zzzzyx Laboratories", "low_confidence", None,
     "shares only a weak industry token; must not resolve silently"),
    # "wwww" really is a prefix of a real firm's "www", so a candidate exists; what matters
    # is that the mention's own identity matched nothing, which keeps it away from resolved.
    ("Qqqq Wwww", "low_confidence", None,
     "only a junk prefix match; the identifying token matched nothing"),
    ("", "skip", None, "empty mentions are dropped before resolution, not resolved"),
]
