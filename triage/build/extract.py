"""Typed entity extraction from document text.

Replaces dictionary lookup, which could only ever find names it already had. Searching 1,440
known firm names through the corpus finds firms and nothing else, misses every company absent
from the table — the filings name suppliers and distributors that have no row — and, lacking
any notion of TYPE, has
to guess from string statistics whether "China" is a company. It is not: it is a GEO, and a
type label settles in one field what capitalisation ratios and document-frequency thresholds
could not settle at all.

Three properties make this affordable to run and safe to trust.

INCREMENTAL. Every result is cached against a hash of (chunk text, model, prompt version).
Adding ten documents costs ten calls, not one per chunk in the corpus. Editing the prompt changes the version and
costs all of them, which is the correct price for changing what extraction means.

CONSTRAINED. The type and predicate vocabularies are closed, so output can be dispatched on.
A model that wants a type it does not have PROPOSES it rather than inventing it silently —
proposals accumulate in `triage/ontology.py` and a person promotes the ones that recur.

PROVENANCE. Every entity carries the sentence it came from, so a link can be traced back to
the text that produced it. A mention attributed to the wrong company still reads fluently and
still carries a citation, so the sentence is the only way anyone checks.

ENTITIES ONLY. No relations are extracted. An edge is a separate claim needing its own
corroboration and its own failure modes, and nothing downstream queries one — what the
document executor needs is "which passages are about this firm", which is a mention table.
"""
from __future__ import annotations
import hashlib
import json
import os

from triage import ROOT
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from . import ontology
from ..core import prompts
from ..core.llm import json_schema_for

# Bumping this invalidates every cached extraction, which is what should happen when the
# instructions change: a cache keyed only on text would keep serving results produced by a
# prompt that no longer exists.
PROMPT_VERSION = "v1"

HERE = ROOT
CACHE_PATH = os.path.join(HERE, "data", "extractions.json")
MAX_CONCURRENCY = 4
# Flush the cache every N new results. Saving only at the end means a run killed at chunk
# 1,200 loses all 1,200 calls — the cache exists to make re-runs cheap and would be empty
# exactly when that mattered most. The write is atomic, so a partial flush is never a
# corrupt file.
SAVE_EVERY = 25


class ExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str                  # the span exactly as written
    type: str                  # from ontology.type_names(), or a proposal
    evidence: str              # the sentence it appeared in
    confidence: str            # "high" | "low"

    @field_validator("text", "evidence", mode="after")
    @classmethod
    def _nonblank(cls, v: str) -> str:
        return v.strip()


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: list[ExtractedEntity]
    proposed_types: list[str]        # types the model wanted and did not have


SCHEMA = json_schema_for(Extraction)


def cache_key(text: str, model: str) -> str:
    h = hashlib.sha256(f"{PROMPT_VERSION}\x00{model}\x00{text}".encode()).hexdigest()
    return h[:32]


@dataclass
class Cache:
    path: str = CACHE_PATH
    data: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def load(self) -> "Cache":
        try:
            with open(self.path, encoding="utf-8") as f:
                self.data = json.load(f)
        except (OSError, ValueError):
            self.data = {}
        return self

    def save(self) -> None:
        # Snapshot under the lock, then write. `json.dump` iterates the dict lazily, so
        # writing it directly while worker threads are still calling `put` raises
        # "dictionary changed size during iteration" — which the periodic flush introduced
        # the moment saving stopped being a single end-of-run event.
        with self._lock:
            snapshot = dict(self.data)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f)
        os.replace(tmp, self.path)          # atomic: a killed run never truncates the cache

    def get(self, key: str):
        with self._lock:
            return self.data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self.data[key] = value


def build_user_prompt(text: str, doc_type: str = "") -> str:
    kind = f"DOCUMENT TYPE\n  {doc_type}\n\n" if doc_type else ""
    return f"{kind}PASSAGE\n{text.strip()}"


class Extractor:
    """`llm` must expose `json(system, user, schema) -> dict`."""

    def __init__(self, llm, cache: Cache | None = None, concurrency: int = MAX_CONCURRENCY):
        self.llm = llm
        self.cache = (cache or Cache()).load()
        self.concurrency = concurrency
        self.system = prompts.system("extractor", vocabulary=ontology.describe())
        self.stats = {"cached": 0, "called": 0, "failed": 0}

    def _one(self, chunk_id: str, text: str, doc_type: str) -> tuple[str, dict | None]:
        key = cache_key(text, getattr(self.llm, "model", "fake"))
        hit = self.cache.get(key)
        if hit is not None:
            self.stats["cached"] += 1
            return chunk_id, hit
        try:
            raw = self.llm.json(self.system, build_user_prompt(text, doc_type), SCHEMA)
            Extraction.model_validate(raw)          # validate before caching a bad shape
        except Exception:
            self.stats["failed"] += 1
            return chunk_id, None
        self.stats["called"] += 1
        self.cache.put(key, raw)
        if self.stats["called"] % SAVE_EVERY == 0:
            self.cache.save()
        return chunk_id, raw

    def run(self, chunks: list[tuple[str, str, str]]) -> dict[str, Extraction]:
        """`chunks` is [(chunk_id, text, doc_type)]. Returns only what parsed."""
        out: dict[str, Extraction] = {}
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            for chunk_id, raw in pool.map(lambda c: self._one(*c), chunks):
                if raw is None:
                    continue
                try:
                    out[chunk_id] = Extraction.model_validate(raw)
                except ValidationError:
                    self.stats["failed"] += 1
        self.cache.save()
        return out

    def record_proposals(self, results: dict[str, Extraction]) -> ontology.Proposals:
        """Types the model asked for. Counted across chunks, because one proposal is a model
        being creative about one passage and twenty is a gap in the vocabulary."""
        props = ontology.Proposals.load()
        known = set(ontology.type_names())
        for ex in results.values():
            for t in ex.proposed_types:
                if t and t not in known:
                    props.propose(t)
        props.save()
        return props


def split_known(results: dict[str, Extraction]) -> tuple[list, list]:
    """(entities with a known type, entities with a proposed one). The second set is kept
    rather than dropped — an unknown type is a finding, not a parse error."""
    known = set(ontology.type_names())
    inside, outside = [], []
    for chunk_id, ex in results.items():
        for e in ex.entities:
            (inside if e.type in known else outside).append((chunk_id, e))
    return inside, outside
