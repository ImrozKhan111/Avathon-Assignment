"""Unsupervised entity resolution — clusters name variants with NO curated word lists.

The tempting way to normalise "Sun Pharmaceutical Industries, Inc." is to hand-write a list
of legal forms and industry words to strip. That approach is wrong for three reasons, and
all three showed up in this corpus:

  1. It cannot be complete. A hand list built from inspecting a few names missed `dba`
     (5.6% of names), `compounding` (3.4%), `pharmacy` (6.3%), `specialty`, and `holdings`.
     Token frequency finds them automatically because that is precisely what they are:
     tokens that recur across many firms and therefore identify none of them.
  2. It is corpus-specific. The list would be wrong for a different industry, a different
     country's legal forms, or a non-English feed — and wrong silently.
  3. It encodes a threshold as a membership test. "industries" is boilerplate in a pharma
     corpus and distinctive in a corpus of two firms. Frequency knows this; a list cannot.

So nothing here is hand-listed. Distinctiveness is measured from the name corpus itself:

    IDF(token) = log(N / df(token))

A token appearing in 41% of names ("inc") gets weight ~0.9; one appearing in a single name
gets ~7.5. Names become IDF-weighted vectors, and two names are the same firm when they are
similar under BOTH of two independent views:

    * word-level  — catches "Pfizer Inc" vs "PFIZER, INC" (same tokens, different noise)
    * char 3-gram — catches "B BRAUN" vs "B. Braun" and typo-level drift, where tokenisation
                    itself differs

Requiring both (`min`, not an average) is what keeps unrelated firms apart: a coincidental
token overlap has to survive a character-level check as well. Clusters are the connected
components of that similarity graph.

Known limitation, stated rather than hidden: bag-of-word-and-gram similarity is order-blind,
so "Pharmacy Innovations" and "Health Innovations Pharmacy, Inc" merge. They share every
token AND most trigrams; no unsupervised signal available here separates them. It is one bad
merge in ~216 multi-member clusters. Splitting it would need a supervised pass or an external
identifier (FEI, DUNS), neither of which the feeds provide.
"""
from __future__ import annotations
import math
import re
from collections import Counter, defaultdict

import numpy as np

# Require agreement from both views. Tuned on the real corpus: at 0.65 the Hospira family
# (6 surface forms, 4 different spellings of its parent clause) resolves to one firm while
# the largest cluster stays at 6 members — i.e. no runaway chaining.
SIM_THRESHOLD = 0.65

# The corporate-parent construction. This is a SYNTACTIC pattern ("<X>, a <Y> Company"),
# not a list of companies — it learns the parent from whatever the text says. FDA states
# this relationship only in prose, so without it the Hospira/Pfizer edge does not exist
# anywhere in the data.
_PARENT_RE = re.compile(
    r",?\s+(?:a|an)\s+(.+?)\s+(?:company|business|affiliate|subsidiary|brand)\b", re.I)


def split_parent(name: str) -> tuple[str, str | None]:
    """'Hospira, Inc., a Pfizer Company' -> ('Hospira, Inc.', 'Pfizer')."""
    m = _PARENT_RE.search(name)
    if not m:
        return name.strip(), None
    base = (name[:m.start()] + name[m.end():]).strip().rstrip(",")
    return base, m.group(1).strip()


def words(s: str) -> list[str]:
    return [t for t in re.sub(r"[^\w\s]", " ", s.lower()).split() if t]


def trigrams(s: str) -> list[str]:
    s = " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "
    return [s[i:i + 3] for i in range(max(0, len(s) - 2))]


def _idf_matrix(strings: list[str], tokenizer) -> tuple[np.ndarray, dict, np.ndarray]:
    docs = [tokenizer(s) for s in strings]
    n = len(docs)
    df = Counter()
    for d in docs:
        df.update(set(d))
    terms = sorted(df)
    index = {t: i for i, t in enumerate(terms)}
    idf = np.array([math.log(n / df[t]) for t in terms], dtype=np.float32)
    m = np.zeros((n, len(terms)), dtype=np.float32)
    for r, d in enumerate(docs):
        for t in set(d):
            m[r, index[t]] = idf[index[t]]
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    return m, index, idf


class NameResolver:
    """Fit on the observed surface forms; assign every one to a cluster."""

    def __init__(self, surfaces: list[str], labels: list[int], parents: list[str | None]):
        self.surfaces = surfaces
        self.labels = labels
        self.parents = parents
        self._idf_cache: dict[str, float] | None = None

    @classmethod
    def fit(cls, surfaces: list[str], threshold: float = SIM_THRESHOLD) -> "NameResolver":
        surfaces = sorted({s.strip() for s in surfaces if s and s.strip()})
        n = len(surfaces)
        if n == 0:
            return cls([], [], [])
        split = [split_parent(s) for s in surfaces]
        bases = [b for b, _ in split]
        parents = [p for _, p in split]

        # Both views must agree, so the CHEAP view can prefilter the expensive one. The
        # trigram space is ~4x larger than the word space, and a full trigram Gram matrix
        # over ~1.8k names dominated the runtime (37s for the test suite). Because a pair
        # needs min(word, gram) >= threshold, any pair failing on words can never qualify —
        # so scoring trigrams only for word-level survivors is EXACT, not an approximation.
        mw, _, _ = _idf_matrix(bases, words)
        sw = mw @ mw.T
        ii, jj = np.where(np.triu(sw, 1) >= threshold)
        del sw

        if len(ii):
            mg, _, _ = _idf_matrix(bases, trigrams)
            # score only the surviving pairs, row by row, instead of the full Gram matrix
            sg = np.einsum("ij,ij->i", mg[ii], mg[jj])
            keep = sg >= threshold
            ii, jj = ii[keep], jj[keep]

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in zip(ii.tolist(), jj.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        labels = [find(i) for i in range(n)]
        return cls(surfaces, labels, parents)

    def clusters(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(self.labels):
            out[lab].append(i)
        return out

    def _token_idf(self) -> dict[str, float]:
        """Cached: this is a property of the whole corpus, not of one cluster. Recomputing
        it per cluster made firms() O(clusters x corpus) — 5s for 1.4k clusters."""
        if self._idf_cache is not None:
            return self._idf_cache
        bases = [split_parent(s)[0] for s in self.surfaces]
        n = max(len(bases), 1)
        df = Counter()
        for b in bases:
            df.update(set(words(b)))
        self._idf_cache = {t: math.log(n / c) for t, c in df.items()}
        return self._idf_cache

    def match_tokens(self, members: list[str], keep_ratio: float = 0.6) -> list[str]:
        """The tokens that actually identify this firm, for matching a mention in free text.

        A question says "how many shortages does Hospira have", but no feed ever wrote the
        bare string "Hospira" — every observed surface carries a legal suffix ("Hospira,
        Inc.", "Hospira Inc. A Pfizer Company"). Matching whole surfaces therefore misses
        the way people actually refer to companies.

        So keep each name's high-information tokens and drop the rest. The cut is RELATIVE
        to the most distinctive token in that same name rather than an absolute frequency
        threshold, because how much boilerplate a name carries varies: "Hospira Inc." needs
        one token dropped, "Fresenius Kabi USA, LLC" needs two kept.
        """
        idf = self._token_idf()
        best: list[str] = []
        for m in members:
            toks = [t for t in words(split_parent(m)[0]) if t in idf]
            if not toks:
                continue
            hi = max(idf[t] for t in toks)
            kept = [t for t in toks if idf[t] >= keep_ratio * hi]
            # prefer the shortest sufficient description of the firm
            if kept and (not best or len(kept) < len(best)):
                best = kept
        return best

    def firms(self) -> tuple[list[dict], dict[str, str]]:
        """Return (firm rows, surface -> firm_id).

        The firm id is derived from the cluster's most distinctive surface form rather than
        assigned as a bare integer, so ids stay readable in a trace and stable across runs
        given the same input (surfaces are sorted before fitting).
        """
        rows, alias_map, used_ids = [], {}, set()
        self._token_idf()                     # warm the cache once, not once per cluster
        for _, idxs in sorted(self.clusters().items(),
                              key=lambda kv: self.surfaces[min(kv[1])]):
            members = [self.surfaces[i] for i in idxs]
            # display name = longest surface: it carries the most information (legal form,
            # geography, parent) for a human reading an answer
            display = max(members, key=len)
            # id stem = shortest surface, which is the variant with the least boilerplate
            stem = min(members, key=len)
            base, _ = split_parent(stem)
            slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")[:40] or "firm"
            firm_id = f"FIRM-{slug}"
            # ids must be unique even if two clusters produce the same slug
            if firm_id in used_ids:            # set membership, not a linear scan
                firm_id = f"{firm_id}-{len(rows)}"
            used_ids.add(firm_id)
            stated = [self.parents[i] for i in idxs if self.parents[i]]
            rows.append({
                "firm_id": firm_id, "name": display,
                "norm_name": " ".join(words(split_parent(stem)[0])),
                "parent": Counter(stated).most_common(1)[0][0] if stated else None,
                "n_aliases": len(members),
                "match_tokens": " ".join(self.match_tokens(members)),
            })
            for m in members:
                alias_map[m] = firm_id
        return rows, alias_map
