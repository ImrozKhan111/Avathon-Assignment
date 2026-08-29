"""Every worked example in a prompt must validate against that agent's own schema.

Few-shot examples and the pydantic model are two statements of the same contract, kept in
different files, and they drift silently: adding a required field leaves five examples in
`agents.yaml` showing an object that would now be rejected. Constrained sampling means the
model emits the field regardless, so nothing fails — it just learns the shape from examples
that disagree with the schema it is being held to. This test is what makes them one contract.
"""
import json

import pytest

from triage.core import prompts
from triage.serve.gate import GateOutput
from triage.serve.planner import QueryDAG
from triage.serve.sql_agent import WireQueryPlan

AGENTS = [("sql", WireQueryPlan), ("gate", GateOutput), ("planner", QueryDAG)]


def json_objects(text: str) -> list[str]:
    """Pull the top-level JSON objects out of a prompt. Examples close with `}` inline, so
    brace-count rather than anchoring on a line."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start:i + 1])
                start = None
    return out


# A prompt also contains JSON FRAGMENTS used to illustrate one field — a single measure, a
# filter — which are not plans and would fail a whole-plan schema. A worked example is an
# object carrying the model's discriminating field.
DISCRIMINATOR = {"sql": "answerable", "gate": "blocked", "planner": "nodes"}


def examples_in(agent: str) -> list[dict]:
    out = []
    for block in json_objects(prompts.system(agent)):
        if block.startswith("{{"):                  # `{{table:x}}` placeholders are not JSON
            continue
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue                                # prose braces, not an example
        if isinstance(obj, dict) and DISCRIMINATOR[agent] in obj:
            out.append(obj)
    return out


@pytest.mark.parametrize("agent,model", AGENTS, ids=[a for a, _ in AGENTS])
def test_every_prompt_example_matches_the_schema(agent, model):
    """Agents that teach by prose rather than by example have nothing to check here; the
    point is that any example present must be one the schema would accept."""
    for obj in examples_in(agent):
        model.model_validate(obj)                   # raises with the offending field named


def test_the_sql_prompt_still_has_its_worked_examples():
    """The check above is vacuous if the examples vanish, so pin that they exist. The sql
    agent is the one that teaches by example — six of them, including the unanswerable case
    and the include_unmatched case, which are the two the model gets wrong without one."""
    objs = examples_in("sql")
    assert len(objs) >= 6
    assert any(o["answerable"] is False for o in objs), "the refusal example is load-bearing"
    assert any(o["include_unmatched"] for o in objs), "include_unmatched needs a worked case"


def test_the_sql_prompt_documents_include_unmatched():
    """The field decides between two different questions and the model cannot infer which
    from the catalogue, so the instruction has to be present, not just the schema."""
    s = prompts.system("sql")
    assert "include_unmatched" in s
    assert "true" in s.lower() and "0 where nothing matched" in s
