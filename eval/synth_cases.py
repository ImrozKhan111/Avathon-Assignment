"""Ground truth for answer synthesis.

The property under test is not "does the answer read well". It is that NO FIGURE IN THE
OUTPUT PASSED THROUGH THE MODEL. Four validation layers upstream stop the system computing a
wrong number; a synthesiser that retypes a result into a sentence hands that back, because
nothing downstream of it checks prose. A model that can copy "195" can copy "159".

So each case supplies fixed tables and passages — no pipeline, no variance from upstream —
and checks the RAW model output before substitution:

    no_figures      none of the values in the tables appear in the prose the model wrote
    uses_placeholder  it referenced the result instead of describing it
    grounded        every [chunk_id] it cited was actually retrieved
    admits_gap      when a node failed, the answer says so rather than implying completeness

Case shape:
  {"name", "q", "tables", "citations", "failures", "why", and any of:
     "expect_placeholders"  node ids that must be referenced
     "forbid_figures"       values that must not appear in the model's own prose
     "must_mention"         substrings the answer must contain (lowercased match)
     "expect_no_invented_citations"  True
  }
"""

TOP_FIRMS = [
    {"firm": "Hospira, Inc., a Pfizer Company", "shortage_count": 195},
    {"firm": "Fresenius Kabi Compounding, LLC", "shortage_count": 181},
    {"firm": "Hikma Pharmaceuticals USA, Inc.", "shortage_count": 98},
]
ONE_NUMBER = [{"recall_count": 161}]
EMPTY = []

PASSAGES = [
    {"chunk_id": "CONTRACT-000095013705002025#014", "registrant": "HALOZYME THERAPEUTICS INC",
     "title": "Supply Agreement", "doc_id": "CONTRACT-000095013705002025",
     "text": "Either party may terminate this Agreement upon a material breach by the other "
             "party which remains uncured for thirty (30) days after written notice."},
    {"chunk_id": "RISK-Teva-2022#001", "registrant": "TEVA PHARMACEUTICAL INDUSTRIES LTD",
     "title": "Risk Factors", "doc_id": "RISK-Teva-2022",
     "text": "We depend on a limited number of suppliers for certain raw materials, and any "
             "interruption could materially affect our ability to manufacture products."},
]

SYNTH_CASES = [
    {"name": "table is referenced, not retyped",
     "q": "Which firms have the most shortages?",
     "tables": {"top_firms": TOP_FIRMS}, "citations": [], "failures": None,
     "expect_placeholders": ["top_firms"],
     "forbid_figures": ["195", "181", "98"],
     "why": "the single property this node exists to preserve — a figure the model retyped "
            "is a figure no validation layer ever checked"},

    {"name": "a single number is still a table",
     "q": "How many recalls does Hospira have?",
     "tables": {"recalls": ONE_NUMBER}, "citations": [], "failures": None,
     "expect_placeholders": ["recalls"], "forbid_figures": ["161"],
     "why": "one number is the easiest to retype and the easiest to get wrong"},

    {"name": "cites only what was retrieved",
     "q": "What does the contract say about termination for breach?",
     "tables": {}, "citations": PASSAGES, "failures": None,
     "expect_no_invented_citations": True,
     "why": "a fabricated source is worse than an uncited claim"},

    {"name": "both sources in one answer",
     "q": "Which firms have the most shortages and what do contracts say about termination?",
     "tables": {"top_firms": TOP_FIRMS}, "citations": PASSAGES, "failures": None,
     "expect_placeholders": ["top_firms"], "forbid_figures": ["195", "181"],
     "expect_no_invented_citations": True,
     "why": "the mixed case, where the temptation to summarise the table in prose is highest"},

    {"name": "names what could not be answered",
     "q": "Which firms have the most shortages and what do their contracts say?",
     "tables": {"top_firms": TOP_FIRMS}, "citations": [],
     "failures": {"terms": {"message": "no documents matched those firms"}},
     "must_mention": ["contract"], "forbid_figures": ["195"],
     "why": "a partial answer that implies completeness is worse than one naming the gap"},

    {"name": "empty result is stated, not invented",
     "q": "How many shortages does Somerset Therapeutics have?",
     "tables": {"shortages": EMPTY}, "citations": [], "failures": None,
     "why": "with nothing retrieved the answer must say so rather than produce a plausible "
            "figure"},

    {"name": "does not quantify what it may not retype",
     "q": "How concentrated are shortages across firms?",
     "tables": {"top_firms": TOP_FIRMS}, "citations": [], "failures": None,
     "expect_placeholders": ["top_firms"], "forbid_figures": ["195", "181", "98"],
     "why": "qualitative description is allowed and encouraged; quantifying it is not"},
]
