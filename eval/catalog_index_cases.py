"""Ground truth for retrieval over the semantic layer.

Slicing the catalogue introduces one failure the stuffed prompt did not have: the metric a
question needs may not be in the slice. Everything downstream still validates, so the
consequence is a REFUSAL rather than a wrong number — but a system that refuses answerable
questions is broken in a way users notice immediately.

So the number that matters here is RECALL. Precision is a cost question (tokens); recall is a
correctness one, and the two must not be traded off by feel.

Case shape: (question, gold_metrics, gold_grain, why)
  gold_metrics  at least one of these must survive into the slice
  gold_grain    the grain the slice must settle on, or None if several are defensible
"""

CATALOG_INDEX_CASES = [
    # ---------------------------------------------------------------- plain counts
    ("How many shortages does Hospira have?", {"shortage_count"}, "shortages",
     "the plainest metric must never be sliced out"),
    ("How many recalls were there?", {"recall_count"}, "recalls",
     "same, on the sibling grain"),
    ("How many products do we list?", {"products.product_ndc"}, "products",
     "a grain reached by no other question in this set"),
    ("How many documents are in the corpus?", {"documents.doc_id"}, "documents",
     "the document grain must remain reachable"),

    # ---------------------------------------------------------------- conditional metrics
    ("How many Class I recalls are there?", {"class_i_recall_count", "recall_count"},
     "recalls", "either the dedicated metric or the countable base must survive"),
    ("Which shortages are still open?", {"current_shortage_count", "shortage_count"},
     "shortages", "status-conditional metric"),
    ("How many recalls are still ongoing?", {"recall_count", "recalls.recall_number"},
     "recalls", "conditional on the recall side"),

    # ---------------------------------------------------------------- rates and averages
    ("What fraction of shortage records have a reason published by FDA?",
     {"reason_given_rate"}, "shortages",
     "a rate is worded nothing like a count, and matching it needs the description rather "
     "than the metric name"),
    ("How long does a recall stay open on average?", {"avg_recall_days_open"}, "recalls",
     "phrased as duration, named as days_open"),
    ("On average how many days pass before a shortage is updated?",
     {"avg_shortage_days"}, "shortages", "paraphrased duration"),

    # ---------------------------------------------------------------- distinct counts
    ("How many different drugs are in shortage?", {"shortages.norm_drug"}, "shortages",
     "'different' is the only signal separating this from shortage_count"),
    ("How many distinct firms have reported a shortage?",
     {"shortages.firm_id", "shortage_count"}, "shortages", "distinct on the firm axis"),

    # ---------------------------------------------------------------- breakdowns
    ("Which firms have the most drug shortages?", {"shortage_count"}, "shortages",
     "a ranking still needs the base metric"),
    ("Show recalls broken down by state.", {"recall_count"}, "recalls",
     "the dimension must not displace the metric in the ranking"),
    ("Shortages by therapeutic category", {"shortage_count"}, "shortages",
     "no verb at all"),

    # ---------------------------------------------------------------- entity questions
    ("How many firms are in the data?", {"firms.firm_id"}, "firms",
     "the firms grain itself"),
    ("How many name spellings were collapsed into firms?", {"firms.n_aliases"}, "firms",
     "worded entirely unlike the metric name"),

    # ---------------------------------------------------------------- zeros must be reachable
    # These are the only questions the firms-grain child counts exist for. They are also the
    # ones most likely to be answered WRONG rather than refused: `recall_count by firm` looks
    # like an answer to "every firm and its recall count" and silently omits the 1,001 firms
    # that have none. The slice has to reach the metric that keeps them.
    ("List every firm and how many recalls it has, including firms with none.",
     {"recalls.recall_number"}, None, "the zeros are the question — the slice must reach a\n      recalls key to count from the firms grain; which grain its METRICS were chosen for\n      does not constrain a composed measure"),
    ("Which firms have no shortages at all?", {"shortages.shortage_id"}, None,
     "absence needs a shortages key counted from the firms grain, with include_unmatched"),
]

# ---------------------------------------------------------------------------------------
# Questions that never say the column's name. This is what the build-time profile is FOR:
# an index over identifiers alone can only match a question phrased in schema vocabulary,
# and nobody asks to "group by classification" — they ask how severe the recalls were, and
# the word that matches is `Class I`, which lives in the data. Profiling took these from
# 5/8 reachable to 7/8. `doc_type` is the one that still misses, honestly recorded rather
# than removed: no value in that column is a word anyone would use for "paperwork".
#
# (question, dimension-or-filter the plan needs)
PARAPHRASE_CASES = [
    ("how severe were the recalls",                "classification"),
    ("which recalls are still open",               "recall_status"),
    ("shortages of injectable drugs",              "dosage_form"),
    ("recalls the company chose to make itself",   "voluntary_mandated"),
    ("which companies file with the SEC",          "is_registrant"),
    ("drugs that are no longer being made",        "status"),
    ("problems with sterility",                    "shortage_reason"),
]
