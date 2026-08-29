"""Retrieval questions phrased the way a person asks them, with objective ground truth.

The existing document cases score whether the right DOC TYPE comes back, which every
retriever passes, so they cannot tell one apart from another. These score whether the right
SECTION comes back, and the truth comes from the document's own heading rather than from
anyone's judgement about relevance.

Each question deliberately avoids the vocabulary of the section that answers it. "Can the
buyer end the deal early" must find a TERMINATION clause without containing the word, which
is exactly the gap a lexical index cannot close and a pretrained embedder can.

    (question, regex the answering chunk's heading must match)
"""
PARAPHRASE_CASES = [
    ("can the buyer end the deal early",                  r"TERMINAT"),
    ("who pays if the medicine hurts a patient",           r"INDEMNIT|INDEMNIF"),
    ("may the customer come and check the factory",        r"INSPECT|AUDIT"),
    ("is this supplier the only one allowed to sell it",   r"EXCLUSIV"),
    ("who owns the machines used to make it",              r"OWNERSHIP OF EQUIPMENT"),
    ("must they keep our information private",             r"^\d*\.?\s*CONFIDENTIALITY"),
]
