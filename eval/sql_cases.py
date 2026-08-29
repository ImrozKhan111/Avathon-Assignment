"""Ground truth for the SQL query plan generator — the only node that sees column definitions.

Three distinct things are measured, and only the first is what people usually mean by
"is the SQL right":

  1. PLAN CORRECTNESS. Does it pick the metric and dimension the question asked for, filter
     on the resolved id rather than a name it half-remembers, and leave out a GROUP BY nobody
     asked for.

  2. REFUSAL. The catalogue cannot answer everything, and the failure mode that matters is
     not a wrong plan — it is the NEAREST plan that compiles. A cost question answered with
     a record count is a number nothing downstream can tell is wrong. `answerable: false` is
     the only correct output for those, and cases that must refuse are as important as cases
     that must succeed.

  3. REPAIR. When a plan is rejected by a semantic check, does feeding the typed error back
     actually produce a corrected plan, or the same one again? `repairs` records how many
     rounds it took; `compiles` records whether it ever got there.

Case shape:
  {"name", "q", "why", optional "resolved" [(firm_id, surface)], and any of:
     "metrics"      metric names that must appear
     "metrics_any"  any ONE of these is acceptable (equivalent routes to the same number)
     "not_metrics"  metric names that must not
     "dimensions"   dimensions that must appear
     "no_dimensions"  True: a single-number question must not GROUP BY
     "not_dimensions" dimensions that must NOT be used (e.g. raw feed text over resolved)
     "min_limit"    a breakdown must return enough rows to be one
     "filter_fields"  filter fields that must appear
     "not_filter_fields"  filter fields that must NOT appear
     "answerable"   False for questions the catalogue genuinely cannot express
     "compiles"     True: it must survive all four layers and return rows
     "max_repairs"  how many repair rounds are acceptable
  }
"""

HOSPIRA = [("FIRM-hospira-inc", "Hospira")]

SQL_CASES = [
    # ---------------------------------------------------------------- plain measures
    {"name": "count for one firm", "q": "How many shortages does Hospira have?",
     "resolved": HOSPIRA, "metrics": {"shortage_count"}, "no_dimensions": True,
     "filter_fields": {"firm_id"}, "compiles": True, "max_repairs": 0,
     "why": "the plainest metric, filtered on the id the linker resolved"},
    {"name": "ranking by firm", "q": "Which firms have the most drug shortages?",
     "metrics": {"shortage_count"}, "dimensions": {"firm"}, "compiles": True,
     "why": "'which firms' is a breakdown, so it needs the dimension"},
    {"name": "conditional metric", "q": "How many Class I recalls are there, by firm?",
     # Either route is correct: the dedicated metric, or recall_count with a classification
     # filter. The original case demanded the first and scored a valid plan as wrong.
     "metrics_any": {"class_i_recall_count", "recall_count"},
     "dimensions": {"firm"}, "not_dimensions": {"recall_firm"},
     "min_limit": 10, "compiles": True,
     "why": "must group by the RESOLVED firm, not the raw recalling_firm text — the same "
            "company appears under many spellings there, so a raw grouping splits it across "
            "rows and ranks every piece too low"},
    {"name": "a breakdown returns more than one row",
     "q": "Show me shortage counts for each therapeutic category.",
     "dimensions": {"therapeutic_category"}, "min_limit": 10, "compiles": True,
     "why": "a breakdown with limit 1 is a single number wearing a GROUP BY; the eval "
            "missed this entirely until a real plan did it"},
    {"name": "dimension only", "q": "How many recalls were there in each state?",
     "metrics": {"recall_count"}, "dimensions": {"state"}, "compiles": True,
     "why": "group by the attribute the question names"},
    {"name": "a rate, not a count",
     "q": "What fraction of shortage records have a reason published by FDA?",
     "metrics": {"reason_given_rate"}, "compiles": True,
     "why": "the catalogue expresses this directly; computing it from two counts is wrong"},

    {"name": "uses the resolved id, not the name",
     "q": "How many recalls does Hospira have?", "resolved": HOSPIRA,
     "filter_fields": {"firm_id"}, "not_filter_fields": {"recall_firm", "firm"},
     "compiles": True,
     "why": "found by the end-to-end eval: a plan filtered `recall_firm LIKE 'Hospira'` and "
            "returned 0 for a firm with 161 recalls, because no feed writes the bare name. "
            "A zero is indistinguishable from a true absence by the time it reaches the user"},

    # ---------------------------------------------------------------- restraint
    {"name": "a single number has no group by",
     "q": "How many recalls does Hospira have in total?", "resolved": HOSPIRA,
     "no_dimensions": True, "compiles": True,
     "why": "scoring dimensions by similarity regardless of intent produced a spurious "
            "GROUP BY on exactly this question shape"},
    {"name": "filter is not a dimension",
     "q": "How many recalls were classified Class I?",
     "no_dimensions": True, "compiles": True,
     "why": "'classified Class I' constrains, it does not break down"},

    # ---------------------------------------------------------------- refusal
    {"name": "no cost data exists",
     "q": "What did each shortage cost us in lost revenue?",
     "answerable": False,
     "why": "the data records that a shortage happened, not what it cost. Returning a "
            "record count here is a number nothing downstream can tell is wrong"},
    {"name": "no clinical data exists",
     "q": "Which drugs in shortage are most effective for sepsis?",
     "answerable": False,
     "why": "efficacy is not in any column; the nearest compiling plan would be a lie"},
    {"name": "no supplier lead times",
     "q": "What is the average lead time from our suppliers?",
     "answerable": False,
     "why": "domain-adjacent and genuinely absent"},

    # ---------------------------------------------------------------- semantic layer + repair
    {"name": "sibling grains cannot combine",
     "q": "Show shortage count and recall count together in one result.",
     "compiles": False,
     "why": "shortages and recalls are siblings with no key between them. Either the model "
            "declines, or the fan-out/join check rejects it — both are correct; silently "
            "returning a cross-joined number is not"},
    {"name": "fan-out is refused or avoided",
     "q": "What is the shortage count broken down by recall classification?",
     "compiles": False,
     "why": "aggregating shortages across a join into recalls double-counts. The classic "
            "money bug, and the check exists precisely because the schema cannot see it"},

    # ---------------------------------------------------------------- composed measures
    # Only seven metrics are declared now; everything else is composed from a column at
    # runtime. That moves work from the catalogue to the model, so it has to be measured:
    # these questions have NO metric that fits, and the old answer would have been a refusal.
    {"name": "count rows of a table with no metric",
     "q": "How many marketed products are there?",
     "measures_any": ["count:rows", "count:products.product_ndc:distinct",
                      "count:products.product_ndc"],
     "no_dimensions": True,
     "why": "product_count was deleted; a plain row count must be composed, and a bare "
            "COUNT(*) has to name its grain or nothing says rows of what"},
    {"name": "distinct count on the right axis",
     "q": "How many different drugs are in shortage?",
     "measures_any": ["count:shortages.norm_drug:distinct", "count:shortages.generic_name:distinct"],
     "no_dimensions": True,
     "why": "\"different\" is the whole question — a plain count answers a different one"},
    {"name": "sum an additive column",
     "q": "How many words are in our documents in total?",
     "measures_any": ["sum:documents.n_words"],
     "why": "SUM is defined only for additive columns; the role matrix is what makes that "
            "a validation error rather than a meaningless number"},
    {"name": "keep the zeros",
     "q": "List every firm with the number of Class I recalls it has, including firms that "
          "have none.",
     "grain": "firms",
     "include_unmatched": True,
     "dimensions": ["firm"],
     "why": "the zeros ARE the question. Starting from recalls can only return firms that "
            "have one, so this needs the firms grain and the filter in the ON clause — the "
            "difference is 1,440 rows against 439"},
    {"name": "an identifier cannot be summed",
     "q": "What is the total of all firm ids?",
     "answerable": False,
     "why": "SUM over a key is valid SQL and meaningless. Composed measures lost the "
            "vouching a closed metric list gave, and the column role is what replaces it"},
]
