"""Ground truth for the document executor.

Retrieval itself is deterministic — BM25 over FTS5 plus a dense index, fused by RRF, no
model — so this eval is free and repeatable. It is still an eval rather than a test because relevance
is a judgement: whether a passage "answers" a question about cure periods is a human call,
and the labels below are that call written down.

Two things are measured.

  RECALL AT K. Both retrieval halves exist because each fails the other's question shape:
  an exact regulatory phrase is BM25's job and paraphrase is the dense side's, and a case set
  containing only one shape would let half the system rot unnoticed. `expect_doc_types` no
  longer discriminates now the corpus is one genre, so a case that needs real ground truth
  names the documents it must reach; `run_paraphrase.py` measures the retrievers against
  each other.

  SCOPING. When a dependency edge has supplied firms, the passages must come from those
  firms. This is the failure the edge exists to prevent: unscoped, the search returns a
  fluent, well-cited answer about companies nobody asked about.

Case shape:
  {"name", "q", "why", and any of:
     "expect_doc_types"  doc types that must appear in the top k
     "expect_doc"        a doc_id that must appear
     "expect_any_doc"    at least one of these doc_ids must appear
     "registrants"       scope handed down from an upstream node
     "expect_only"       every hit must come from a registrant matching one of these
     "expect_empty"      True: a scope matching nothing must return nothing
     "k"                 how many hits to ask for (default 5)
  }
"""

DOCS_CASES = [
    # ---------------------------------------------------------------- lexical shapes
    {"name": "exact regulatory phrase", "q": "current good manufacturing practice",
     "expect_doc_types": {"risk_factors"},
     "why": "verbatim regulatory language, present in 4 chunks; BM25's shape"},
    {"name": "product liability", "q": "product liability claims and litigation",
     "expect_doc_types": {"risk_factors"},
     "why": "a phrase that appears literally in the filings"},
    {"name": "counterfeiting", "q": "counterfeit versions of our products",
     "expect_doc_types": {"risk_factors"},
     "why": "narrow vocabulary with no catalogue overlap at all"},

    # ---------------------------------------------------------------- semantic shapes
    {"name": "paraphrased supply risk",
     "q": "problems caused by depending on a single manufacturing site",
     "expect_doc_types": {"risk_factors"},
     "why": "shares almost no token with 'single source supplier' — the dense side's shape, "
            "and BM25 alone returns nothing useful"},
    {"name": "paraphrased quality failure",
     "q": "what happens when a plant fails an inspection",
     "expect_doc_types": {"risk_factors"},
     "why": "meaning, not wording"},

    # ---------------------------------------------------------------- scoping
    {"name": "scoped to one registrant", "q": "supply chain risk",
     "registrants": ["Pfizer Inc."], "expect_only": ["pfizer"],
     "why": "the dependency edge supplied the firm; every passage must be that firm's"},
    {"name": "scoped to several registrants", "q": "risks of relying on third parties",
     "registrants": ["Teva Pharmaceuticals USA, Inc.", "Viatris Inc"],
     "expect_only": ["teva", "viatris"],
     "why": "an upstream ranking hands down more than one firm"},
    {"name": "scope matching nothing returns nothing",
     "q": "manufacturing disruption", "registrants": ["Zzzzyx Holdings LLC"],
     "expect_empty": True,
     "why": "the upstream firms have no documents. Falling back to unscoped hits would "
            "answer about other companies without saying so — the exact wrong-companies "
            "bug the edge exists to prevent"},
    {"name": "legal boilerplate is not a scope",
     "q": "supply risk", "registrants": ["Pharmaceuticals Inc."],
     "expect_empty": True,
     "why": "'Pharmaceuticals' and 'Inc' match every registrant in the corpus; if they "
            "count as identifying, scoping silently becomes a no-op"},

    # ---------------------------------------------------------------- unscoped baseline
    {"name": "unscoped returns the full k", "q": "manufacturing", "k": 5,
     "expect_doc_types": {"risk_factors"},
     "why": "with no upstream node there is nothing to scope to, and the search should "
            "still fill the result set"},
]
