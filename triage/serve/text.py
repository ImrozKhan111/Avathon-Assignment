"""Shared text primitives.

These live in one place because two components independently needed "is this the same word"
and quietly disagreed. The gate's scope check treated "counts" and "count" as different
tokens while the planner's metric matcher stemmed them together, so a question the planner
could answer was refused before it ever got there.
"""
from __future__ import annotations
import re

_WORD = re.compile(r"[^\w\s]")


def stem(t: str) -> str:
    """Crude English plural stripping.

    Only the trailing "s". An "es" rule looks tempting but over-strips the word this exists
    for: "shortages" -> "shortag", which matches nothing, while "shortage" is left alone, so
    the two forms never meet.
    """
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"                      # companies -> company
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]                            # shortages -> shortage, counts -> count
    return t


def tokens(s: str, min_len: int = 2) -> list[str]:
    """Stemmed content tokens. `min_len` applies BEFORE stemming."""
    return [stem(t) for t in _WORD.sub(" ", (s or "").lower()).split() if len(t) >= min_len]
