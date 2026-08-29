"""The model seam — the one place in the repo that talks to Anthropic.

Everything else in `triage/` is deterministic on purpose: the compiler, the four semantic
checks, the catalogue-closed `QueryPlan` types, RRF fusion. Those are guardrails, and their
value is precisely that they are not a model. What was wrong was extending "deterministic"
to the two nodes that are irreducibly language problems — reading a question and deciding
what it asks for. Those were being done by IDF similarity and head-noun regexes with
hand-tuned constants, which is a language model reimplemented badly.

So the model lives here, behind one narrow interface. Its caller today is:

    triage/gate.py          question + history -> one self-contained question, or a refusal

`pytest -q` stays hermetic by injecting a fake client rather than by keeping a rule-based
fallback: CI never sets a key, and the live eval that does is opt-in.

The output contract is a JSON Schema, enforced server-side via `output_config.format`. That
is deliberately NOT the last line of defence — `QueryPlan` validation is. The schema stops
malformed JSON; pydantic stops a plan that is well-formed and wrong.
"""
from __future__ import annotations
import json
import time
import os
from pathlib import Path

from . import obs

# Which model runs every node. Overridable per process, because "is the cheap one good
# enough" is a question the evals can answer rather than one to guess at: run
# `python -m eval.run_all` under two values and compare.
#
#     TRIAGE_MODEL=claude-haiku-4-5 python -m eval.run_all
#
# Every node here is a constrained extraction into a closed schema, which is the shape small
# models handle best — and the four validation layers mean a bad plan is caught rather than
# believed. That is what makes trading down defensible here and not elsewhere.
DEFAULT_MODEL = "claude-haiku-4-5"
MAX_TOKENS = 8000
DEFAULT_EFFORT = "medium"

# Adaptive thinking and `output_config.effort` are not accepted by every model — Haiku 4.5
# rejects both with a 400. The request shape has to follow the model, so a cheap run is a
# configuration change and not a code change.
_SUPPORTS_EFFORT_AND_ADAPTIVE = ("opus-5", "opus-4-8", "opus-4-7", "opus-4-6",
                                 "sonnet-5", "sonnet-4-6", "fable-5", "mythos-5")


# Per-node overrides. Not premature tuning — the evals measured it. On Haiku 4.5 the
# planner, SQL agent and synthesiser all score 100%, because each is a constrained
# extraction into a closed schema with validation layers behind it. The GATE is different:
# it makes an open-ended judgement about whether a question is in scope, with nothing
# downstream to catch a wrong call, and Haiku refuses valid questions there — 15/19 on the
# in-scope cases against 19/19 for a stronger model, which cascades into refused document
# questions end to end.
#
# So the money goes where measurement says it is needed and nowhere else.
NODE_MODELS = {
    "gate": "claude-sonnet-5",
}


def model_name(node: str | None = None) -> str:
    """`TRIAGE_MODEL_<NODE>` beats `TRIAGE_MODEL` beats the per-node default beats
    `DEFAULT_MODEL`, so a whole run can be pinned to one model for comparison."""
    load_env()
    if node:
        specific = os.environ.get(f"TRIAGE_MODEL_{node.upper()}")
        if specific:
            return specific
    override = os.environ.get("TRIAGE_MODEL")
    if override:
        return override
    return (NODE_MODELS.get(node or "") or DEFAULT_MODEL)


def supports_thinking(model: str) -> bool:
    return any(tag in model for tag in _SUPPORTS_EFFORT_AND_ADAPTIVE)

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class LLMUnavailable(RuntimeError):
    """No key, or the SDK is not installed. Callers fall back to the rules."""


def load_env(path: Path = _ENV_PATH) -> None:
    """Read `.env` into os.environ without adding a python-dotenv dependency. Existing
    environment variables win — an explicitly exported key should beat a stale file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def api_key() -> str | None:
    load_env()
    return os.environ.get("ANTHROPIC_API_KEY") or None


def available() -> bool:
    if api_key() is None:
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


class Claude:
    """A thin JSON-in/JSON-out wrapper. Deliberately not a chat abstraction — every caller
    wants one structured answer to one question, with no conversation state.

    Every failure leaves here as `LLMUnavailable`, so no caller has to import `anthropic` or
    know its exception hierarchy."""

    def __init__(self, model: str | None = None, effort: str = DEFAULT_EFFORT, client=None,
                 node: str | None = None, trace_id: str = "-"):
        self.node = node
        # Held on the client rather than read from ambient state, so a call logs under the
        # right question no matter which thread the caller is running on. One client is built
        # per node per question, which is exactly the lifetime this id has.
        self.trace_id = trace_id
        self.model = model or model_name(node)
        self.effort = effort
        self.calls: list[dict] = []          # per-process record, surfaced in the trace
        if client is not None:
            self._client = client
            return
        key = api_key()
        if key is None:
            raise LLMUnavailable(
                "ANTHROPIC_API_KEY is not set. Put it in .env (gitignored) or export it.")
        try:
            import anthropic
        except ImportError as e:                     # pragma: no cover - env-dependent
            raise LLMUnavailable("the `anthropic` package is not installed") from e
        self._client = anthropic.Anthropic(api_key=key)

    def _call(self, system: str, turns: list[dict], schema: dict,
              effort: str | None = None) -> dict:
        """The single request path. `json` and `chat` differ only in how the message list is
        built, and keeping two near-identical copies of the request meant a fix to one
        silently missed the other."""
        kwargs: dict = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": [{"type": "text", "text": system,
                        "cache_control": {"type": "ephemeral"}}],
            "messages": turns,
        }
        output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
        if supports_thinking(self.model):
            kwargs["thinking"] = {"type": "adaptive"}
            output_config["effort"] = effort or self.effort
        kwargs["output_config"] = output_config

        t0 = time.perf_counter()
        try:
            resp = self._client.messages.create(**kwargs)
        except Exception as e:
            obs.log("llm.call", qid=self.trace_id, model=self.model, node=self.node,
                    ms=round((time.perf_counter() - t0) * 1000, 1),
                    ok=False, error=type(e).__name__)
            # The seam exists so callers never import `anthropic` to know what went wrong.
            # Leaking a RateLimitError here would make every caller handle the SDK's
            # exception hierarchy, which is the thing a seam is supposed to prevent.
            raise LLMUnavailable(f"{type(e).__name__}: {e}") from e

        usage = {
            "model": self.model,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "cache_read": getattr(resp.usage, "cache_read_input_tokens", 0),
            "stop_reason": resp.stop_reason,
        }
        self.calls.append(usage)
        # Cache reads are logged because they are most of the cost story: the catalogue and
        # the system prompts are cached, so a run where they MISS is several times the price
        # of one where they hit, and nothing else would show you that.
        obs.log("llm.call", qid=self.trace_id,
                ms=round((time.perf_counter() - t0) * 1000, 1), ok=True,
                node=self.node, **{k: v for k, v in usage.items() if k != "model"},
                model=self.model)
        if resp.stop_reason == "refusal":
            raise LLMUnavailable("the model declined the request")
        if resp.stop_reason == "max_tokens":
            # Structured output guarantees valid JSON only if generation finished. Truncated
            # output is still syntactically incomplete, and `json.loads` would raise from
            # inside the seam with nothing explaining why.
            raise LLMUnavailable(f"response hit max_tokens ({MAX_TOKENS}); output truncated")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return json.loads(text)

    def json(self, system: str, user: str, schema: dict, *, effort: str | None = None) -> dict:
        """One structured call."""
        return self._call(system, [{"role": "user", "content": user}], schema, effort)

    def chat(self, system: str, turns: list[dict], schema: dict,
             *, effort: str | None = None) -> dict:
        """Same, with a caller-supplied message list — used for the repair round, where the
        model needs to see its own rejected plan and the validation errors."""
        return self._call(system, turns, schema, effort)


# ---------------------------------------------------------------- schemas from pydantic
# Unsupported by `output_config.format`. Pydantic emits several of these for perfectly
# ordinary field types, so a schema handed straight from `model_json_schema()` to the API
# is rejected — `maxItems` on a bounded list was the first one to bite.
_UNSUPPORTED_SCHEMA_KEYS = {
    "title", "default", "examples", "$comment", "deprecated", "readOnly", "writeOnly",
    "maxItems", "minItems", "uniqueItems", "maxLength", "minLength", "pattern",
    "maximum", "minimum", "exclusiveMaximum", "exclusiveMinimum", "multipleOf",
    "maxProperties", "minProperties", "format",
}


def _strip(node, defs: dict):
    """Inline `$ref`s and drop keywords the constrained sampler does not accept."""
    if isinstance(node, list):
        return [_strip(n, defs) for n in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        merged = {**defs.get(name, {}), **{k: v for k, v in node.items() if k != "$ref"}}
        return _strip(merged, defs)
    out = {}
    for k, v in node.items():
        if k in _UNSUPPORTED_SCHEMA_KEYS or k == "$defs":
            continue
        out[k] = _strip(v, defs)
    if out.get("type") == "object":
        # The API requires both for an object, and pydantic only emits `required` for
        # fields without defaults — so a defaulted field would silently become optional.
        out.setdefault("additionalProperties", False)
        if "properties" in out:
            out["required"] = list(out["properties"])
    return out


def json_schema_for(model_cls) -> dict:
    """The JSON Schema for a pydantic model, in the dialect `output_config.format` accepts.

    Deriving the wire schema from the model means there is ONE definition of the output
    shape. Hand-writing the schema next to a pydantic class that parses it is the classic
    two-lists-that-drift bug — and it drifts silently, because a schema that no longer
    matches the model still produces valid JSON, just JSON the model then rejects.
    """
    raw = model_cls.model_json_schema()
    out = _strip(raw, raw.get("$defs", {}))
    # Pydantic puts the CLASS DOCSTRING here. That text is written for whoever maintains the
    # model, not for the sampler, and shipping it means paying input tokens on every call to
    # explain our own design decisions to Claude. Field-level `Field(description=...)` is
    # kept — that IS written for the model and earns its tokens.
    out.pop("description", None)
    return out
