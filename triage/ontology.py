"""The entity and relation vocabulary, and how it is allowed to grow.

The job is ENTITIES ONLY — find them, normalise them, link them to a row. No relations
between them: an edge is a claim about how two things relate, which needs its own extraction,
its own corroboration and its own way of being wrong, and nothing here queries one. A mention
table that answers "which passages are about this firm" is the whole requirement.

Two competing requirements. Extraction has to be CLOSED, or a model invents forty type names
and nothing downstream can dispatch on them. But a closed vocabulary written once is wrong
the moment the corpus changes, and nobody notices because the extractor simply forces every
new thing into an existing box.

So the vocabulary is closed at extraction time and open over the life of the corpus. A model
may propose a type it thinks is missing; proposals accumulate, and a person promotes them:

    emergent  ->  pending  ->  approved
    (proposed)   (seen often   (a person said yes; now
                  enough to     part of the closed set)
                  be worth
                  asking about)

That middle step is why this is not just "let the model invent types". A proposal seen once
is noise; the same proposal arriving from twenty chunks is a gap in the vocabulary.

GROUNDING is the other half. A type is only useful if you know what it resolves to, and
there are three honest answers:

    ORG      -> firms.firm_id        an identifier exists: a real entity link
    DRUG     -> shortages.norm_drug  a value exists, no id: matchable, not linkable
    DURATION -> nothing              a property of something else, never an entity

The third is not a failure. A cure period is a duration and the most useful thing in a supply
agreement, and it is still not an entity — it is a property of the obligation it qualifies.
Forcing it into an entity table is how a graph fills with nodes nobody can query.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONTOLOGY_PATH = os.path.join(HERE, "prompts", "ontology.json")

# Proposals seen in at least this many chunks are worth a person's attention. Below it a
# proposal is one model being creative about one passage.
PROMOTE_AFTER = 5


@dataclass(frozen=True)
class EntityType:
    name: str
    description: str
    grounds_to: str | None      # "table.column" holding the canonical values, or None
    linkable: bool              # does an id exist, or only a string to match?


# The closed set for THIS corpus: FDA supply data plus supply agreements and risk factors.
# Deliberately small. Every type here either grounds somewhere or is a thing a supply
# question is actually about.
ENTITY_TYPES: tuple[EntityType, ...] = (
    EntityType("ORG", "a company: a manufacturer, supplier, customer, distributor or filer",
               "firms.name", True),
    EntityType("DRUG", "a drug or active ingredient, generic or brand",
               "products.generic_name", False),
    EntityType("PRODUCT", "a specific marketed product, identified by NDC",
               "products.product_ndc", True),
    EntityType("GEO", "a country, state or region — NOT a company named after one",
               "recalls.country", False),
    EntityType("FACILITY", "a named manufacturing site, plant or address", None, False),
    EntityType("REGULATION", "a cited rule or standard, e.g. 21 CFR 211.22", None, False),
    EntityType("DOC_REF", "a reference to another document or exhibit", None, False),
)

# Literals. Present, useful, and deliberately NOT entities: a duration is a property of the
# obligation it qualifies, not a thing with an identity. Extracted as attributes of a
# relation, never as nodes.
PROPERTY_TYPES: tuple[str, ...] = ("DATE", "DURATION", "MONEY", "PERCENT", "QUANTITY")

def type_names() -> list[str]:
    return [t.name for t in ENTITY_TYPES]


def by_name(name: str) -> EntityType | None:
    return next((t for t in ENTITY_TYPES if t.name == name), None)


def linkable_types() -> list[str]:
    return [t.name for t in ENTITY_TYPES if t.linkable]


def describe() -> str:
    """The vocabulary as the extractor is shown it — generated, so adding a type here
    changes the prompt on the next call with nothing else to edit."""
    ents = "\n".join(
        f"  {t.name:<11} {t.description}"
        + ("" if t.grounds_to else "   (no master data; extract it, do not expect a link)")
        for t in ENTITY_TYPES)
    props = ", ".join(PROPERTY_TYPES)
    return (f"ENTITY TYPES — use exactly these names.\n{ents}\n\n"
            f"PROPERTIES, not entities: {props}. A duration or a sum of money describes "
            f"something else; it is an attribute of whatever it qualifies, not a thing with "
            f"an identity of its own. Do not emit one as an entity.")


# ---------------------------------------------------------------- open world
@dataclass
class Proposals:
    """Types the extractor asked for and does not have. Persisted beside the prompts,
    because this is vocabulary, not data — it belongs where a person will look for it."""
    node: dict[str, int] = field(default_factory=dict)
    approved_node: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str = ONTOLOGY_PATH) -> "Proposals":
        try:
            with open(path, encoding="utf-8") as f:
                return cls(**json.load(f))
        except (OSError, TypeError, ValueError):
            return cls()

    def save(self, path: str = ONTOLOGY_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"node": self.node, "approved_node": self.approved_node},
                      f, indent=2, sort_keys=True)

    def propose(self, name: str, n: int = 1) -> None:
        self.node[name] = self.node.get(name, 0) + n

    def pending(self, threshold: int = PROMOTE_AFTER) -> list[tuple[str, int]]:
        """Proposals seen often enough to be a gap rather than a one-off — the queue a
        person is asked to look at."""
        return sorted(((k, v) for k, v in self.node.items()
                       if v >= threshold and k not in self.approved_node),
                      key=lambda kv: -kv[1])

    def approve(self, name: str) -> None:
        self.approved_node.append(name)
