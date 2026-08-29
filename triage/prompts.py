"""Prompts, loaded from `prompts/agents.yaml` rather than embedded in the code.

Why a file. A prompt is the part of this system most likely to be edited by someone who is
not editing Python — to tighten a rule, to add a worked example, to see what the model is
actually being told before blaming the model. Buried as a module constant among
`_NAME_FILTER_COLUMNS` and a pydantic class, it is findable only by someone who already
knows the codebase. In a file it is findable by anyone.

Why only the SYSTEM half. The per-request USER text interleaves live data — the conversation
history, the entities the linker resolved, the slice of the catalogue this question needs —
and none of that can live in a static file. Splitting one prompt across a file AND a function
would be worse than either, so the split is at the seam that already exists: static
instructions here, dynamic evidence assembled in each agent.

    python -m triage.prompts                       list the agents
    python -m triage.prompts gate                  the system prompt as sent
    python -m triage.prompts gate "why the delay"  the FULL request, system and user

That last form is the point. Reading the system prompt tells you what the model was told in
general; it does not tell you what it saw for one question. When an answer is wrong, the
assembled prompt is the first thing worth looking at, and reconstructing it by hand from four
functions is exactly the friction that stops anyone doing it.
"""
from __future__ import annotations
import os
import sys
from string import Template

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS_PATH = os.path.join(HERE, "prompts", "agents.yaml")

_cache: dict | None = None


def load(path: str = PROMPTS_PATH) -> dict:
    global _cache
    if _cache is None:
        with open(path, encoding="utf-8") as f:
            _cache = yaml.safe_load(f)
    return _cache


def reload(path: str = PROMPTS_PATH) -> dict:
    """Drop the cache — for tests, and for anyone editing the YAML in a live session."""
    global _cache
    _cache = None
    return load(path)


def system(agent: str, **overrides) -> str:
    """The system prompt for one agent, with `${name}` placeholders filled.

    `Template.safe_substitute`, not `str.format`: the prompts are full of ordinary braces —
    `{{table:node_id}}`, and whole JSON examples — and `format` would try to interpret every
    one of them. `$` appears nowhere in the prompt text, so it is a safe sigil.
    """
    doc = load()
    if agent not in doc:
        raise KeyError(f"unknown agent {agent!r}; known: {sorted(doc)}")
    entry = doc[agent]
    variables = {**(entry.get("variables") or {}), **overrides}
    return Template(entry["system"]).safe_substitute(variables)


def purpose(agent: str) -> str:
    return load().get(agent, {}).get("purpose", "")


def agents() -> list[str]:
    return sorted(load())


# ---------------------------------------------------------------- inspection
def assemble(agent: str, question: str) -> tuple[str, str]:
    """(system, user) exactly as the agent would send them for `question`.

    Imports live inside the branches so this module stays importable with no database — the
    gate and planner need none, while the SQL agent needs the catalogue and the synthesiser
    needs results to describe.
    """
    sysmsg = system(agent)
    if agent == "gate":
        from .gate import build_user_prompt, describe_scope
        return sysmsg, build_user_prompt(question, [], describe_scope())
    if agent == "planner":
        from .planner import build_user_prompt
        return sysmsg, build_user_prompt(question, [])
    if agent == "sql":
        from .sql_agent import build_user_prompt
        user, _slice = build_user_prompt(question, [("FIRM-example", "Example Corp")])
        return sysmsg, user
    if agent == "synth":
        from .synthesizer import build_user_prompt
        return sysmsg, build_user_prompt(
            question, {"example_node": [{"firm": "Example Corp", "shortage_count": 42}]},
            [{"chunk_id": "CONTRACT-0001#007", "registrant": "Example Corp",
              "title": "Supply Agreement", "text": "Either party may terminate ..."}])
    raise KeyError(agent)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("agents:\n")
        for name in agents():
            print(f"  {name:<10}{purpose(name)}")
        print(f"\n  python -m triage.prompts <agent> [question]")
        return 0
    agent = argv[1]
    if len(argv) == 2:
        print(system(agent))
        return 0
    sysmsg, user = assemble(agent, " ".join(argv[2:]))
    bar = "=" * 78
    print(f"{bar}\nSYSTEM  ({len(sysmsg):,} chars)\n{bar}\n{sysmsg}")
    print(f"\n{bar}\nUSER    ({len(user):,} chars)\n{bar}\n{user}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
