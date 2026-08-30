"""Retrieval questions phrased the way a person asks them, with objective ground truth.

The document cases in `docs_cases.py` score whether the right DOC TYPE comes back. With one
doc type in the corpus that check is now vacuous, and it never separated one retriever from
another anyway. These score whether the right PASSAGE comes back.

Ground truth is a regex over the answering passage's TEXT, and each question is written to
share no vocabulary with it: "what if only one company can make an ingredient" has to find
`sole source` without containing the phrase. That is exactly the gap a lexical index cannot
close and a pretrained embedder can, so the comparison between BM25, embeddings and their
fusion is a real one rather than a formality.

The patterns are narrow on purpose — each matches between three and ten of the 207 chunks,
so recall@5 is not something a retriever can stumble into.

    (question, regex the answering chunk's text must match)
"""
PARAPHRASE_CASES = [
    ("what if only one company can make an ingredient",
     r"(?i)sole source|single source|sole supplier|only source"),
    ("who pays if a patient is harmed by the medicine",
     r"(?i)product liability"),
    ("fake versions of their medicine being sold",
     r"(?i)counterfeit"),
    ("dangers of making things abroad",
     r"(?i)outside the United States|foreign (manufactur|suppl)"),
    ("what if ingredients get more expensive",
     r"(?i)cost of raw material|raw material (price|cost)"),
    ("someone breaking into their computer systems",
     r"(?i)cyber|information security|data breach"),
]
