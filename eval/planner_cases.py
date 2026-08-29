"""Ground truth for the planner: one question in, a typed dependency DAG out.

The planner makes exactly one kind of decision — which executor each piece of work belongs
to, and which pieces must wait for which others. So these cases test shape, not content:
node kinds, node count, and above all EDGES.

Edges are where the money is. Two nodes with no edge run concurrently; two nodes with an
edge run in sequence and the second is scoped by the first's result. Get that backwards in
the "independent" direction and you pay two round trips for nothing. Get it backwards in
the "dependent" direction and the document search runs unscoped over the whole corpus,
producing a fluent, well-cited answer about the wrong companies — which nothing downstream
can detect.

Case shape:
  {"name", "q", "why", and any of:
     "kinds"        set of node kinds the plan must contain
     "not_kinds"    kinds it must NOT contain
     "n_nodes"      exact node count
     "max_nodes"    upper bound (for questions with more than one defensible shape)
     "waves"        number of execution waves — 1 means fully parallel
     "has_edge"     True/False: does any node depend on another
  }
"""

PLANNER_CASES = [
    # ---------------------------------------------------------------- single node
    {"name": "plain aggregate", "q": "How many shortages does Hospira have?",
     "kinds": {"sql"}, "not_kinds": {"docs"}, "n_nodes": 1, "waves": 1,
     "why": "one measure, one table; a second node is invented work"},
    {"name": "ranked aggregate", "q": "Which firms have the most drug shortages?",
     "kinds": {"sql"}, "not_kinds": {"docs"}, "n_nodes": 1,
     "why": "a breakdown is still one query"},
    {"name": "pure document question",
     "q": "What is the remedy if a supplier delivers late?",
     "kinds": {"docs"}, "not_kinds": {"sql"}, "n_nodes": 1,
     "why": "no measure can answer a question about contract remedies"},
    {"name": "contract clause with no entity",
     "q": "What do supply agreements say about force majeure notice periods?",
     "kinds": {"docs"}, "not_kinds": {"sql"}, "n_nodes": 1,
     "why": "retrieval only; nothing to count"},
    {"name": "compound object is one intent",
     "q": "Shortages and recalls by firm",
     "kinds": {"sql"}, "not_kinds": {"docs"},
     "max_nodes": 2,
     "why": "a compound OBJECT may be two queries but never a document node"},

    # ---- subjects the hand-written boundary never mentioned -----------------------------
    # Both found by diffing the planner's prose against the catalogue: `chunks` was a grain
    # with a working metric the planner had never been told existed, and 11 of 22 dimensions
    # were unmentioned. The eval scored 48/48 while blind to exactly this.
    {"name": "a subject the prose omitted", "q": "How many text chunks are indexed?",
     "kinds": {"sql"}, "not_kinds": {"docs"}, "n_nodes": 1,
     "why": "`chunks` is a real grain with a real metric; a hand-written executor "
            "description had silently dropped it"},
    {"name": "a dimension the prose omitted", "q": "How many recalls were there per country?",
     "kinds": {"sql"}, "not_kinds": {"docs"}, "n_nodes": 1,
     "why": "`country` is groupable and was never hinted at, so routing rested on a stale "
            "description"},
    {"name": "another omitted dimension",
     "q": "How many shortages are there for each stated reason?",
     "kinds": {"sql"}, "not_kinds": {"docs"}, "n_nodes": 1,
     "why": "`shortage_reason` likewise"},

    # ---------------------------------------------------------------- independent pair
    {"name": "both halves name the entity",
     "q": "How many recalls does Hospira have, and what does Hospira's contract say "
          "about breach?",
     "kinds": {"sql", "docs"}, "n_nodes": 2, "waves": 1, "has_edge": False,
     "why": "both halves are answerable immediately; an edge here serialises for nothing "
            "and doubles the latency"},
    {"name": "two named firms, two sources",
     "q": "How many shortages does Teva have, and what do Pfizer's agreements say about "
          "termination?",
     "kinds": {"sql", "docs"}, "waves": 1, "has_edge": False,
     "why": "different entities, no dependency between them"},

    # ---------------------------------------------------------------- genuine dependency
    {"name": "documents scoped by a ranking",
     "q": "Which firms have the most shortages, and what do their contracts say about "
          "termination?",
     "kinds": {"sql", "docs"}, "n_nodes": 2, "waves": 2, "has_edge": True,
     "why": "'their' refers to firms only the first node can name; run in parallel the "
            "document search has nothing to scope to and answers about other companies"},
    {"name": "documents scoped by a filtered ranking",
     "q": "For the firms with the most Class I recalls, what do their supply agreements "
          "say about quality failures?",
     "kinds": {"sql", "docs"}, "waves": 2, "has_edge": True,
     "why": "same shape; the entity set is a result, not a mention"},
    {"name": "aggregate over an entity set the tables must produce first",
     "q": "What supply risks do the firms with the most shortages disclose in their filings?",
     "kinds": {"sql", "docs"}, "waves": 2, "has_edge": True,
     "why": "the filings to search are determined by the ranking"},

    # ---------------------------------------------------------------- restraint
    {"name": "smallest graph that answers it",
     "q": "How many Class I recalls were there in 2023?",
     "n_nodes": 1, "kinds": {"sql"},
     "why": "a filter is not a second node"},
    {"name": "no runaway decomposition",
     "q": "Tell me about Hospira's shortages, recalls, products and contracts.",
     "max_nodes": 6,
     "why": "the node cap must hold; a plan that fans out past it is refused outright"},
]
