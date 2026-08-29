"""The SQL query plan generator — the only node that sees column definitions.

The planner decided this piece of work belongs to the tables. This module decides WHAT to
ask them, and it is the one place in the system where the model is given the catalogue:
metric names and their grain, groupable dimensions, filterable columns and their types.

What the model produces is not SQL. It fills a typed `QueryPlan`, and everything after that
is deterministic:

    model -> WireQueryPlan          constrained sampling; enums closed over the catalogue
          -> QueryPlan              pydantic; a hallucinated metric is an Enum violation
          -> semantic checks        join-path reachability, fan-out, filter types
          -> compiler               parameterised SQL, every column from the catalogue
          -> EXPLAIN QUERY PLAN     dry run; compiles-but-won't-run is a structural bug
          -> rows

Four independent layers, none of which the model can talk its way past. That ordering is
the entire argument for letting a model near this data at all: the expensive failure is not
a malformed plan, it is a well-formed plan that quietly counts the wrong rows, and the
semantic layer exists specifically to catch the ones the type system cannot.

The repair loop is why the layers return errors instead of just refusing. A rejected plan
goes back with the reason attached, once. That is not politeness — `plan.py` promises "a
repair hint", and a validation error nobody feeds back is a wasted diagnosis.
"""
from __future__ import annotations
import json
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from ..core import catalog, db
from . import catalog_index, compiler
from ..core import prompts
from ..core.errors import (AgentError, CapabilityGap, MalformedPlanError, SemanticError,
                     TransientError)
from ..core.llm import json_schema_for
from .plan import GrainName, MetricName, QueryPlan

# Enums built FROM the catalogue, exactly as `plan.py` does it — so the constrained sampler
# cannot emit a name that does not exist, and adding a metric widens what is reachable with
# no second list to update.
DimensionName = Enum("DimensionName", {d: d for d in catalog.dimension_names()}, type=str)
FilterField = Enum("FilterField", {f: f for f in catalog.filter_names()}, type=str)
OrderBy = Enum("OrderBy", {**{"none": ""},
                           **{m: m for m in catalog.metric_names()},
                           **{d: d for d in catalog.dimension_names()}}, type=str)
# Columns a runtime measure may aggregate, and the aggregates themselves. Both closed, so a
# composed measure is as unfakeable as a declared metric name — what the catalogue can no
# longer vouch for is the PAIR, which `plan.Measure` checks against the column's role.
# "rows" rather than "" for the row count: the empty string is the internal representation,
# but a prompt that tells a model to emit "" invites it to omit the field instead.
MeasureColumn = Enum("MeasureColumn", {**{"rows": "rows"},
                                       **{c.replace(".", "_"): c
                                          for c in catalog.measure_columns()}}, type=str)
AggName = Enum("AggName", {a: a for a in catalog.AGGS if a != "count_distinct"}, type=str)

MAX_REPAIRS = 1

# Columns holding a firm's NAME rather than its id. Filtering on any of these when the linker
# already resolved an id is the bug the fifth check exists to stop — `firm` included, because
# `firms.name` is "Hospira, Inc., a Pfizer Company" and nobody types that.
_NAME_FILTER_COLUMNS = {"firm", "firm_norm", "recall_firm", "parent", "registrant"}


class WireFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: FilterField
    op: Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "like"]
    # Always a list, even for scalar operators. `QueryPlan.Filter.value` is `Any`, which has
    # no JSON Schema the sampler can be constrained by; a list of strings does, and the
    # collapse back to a scalar is one line below. SQLite applies column affinity to a bound
    # text parameter, so numeric columns still compare correctly.
    values: list[str]


class WireMeasure(BaseModel):
    """A measure composed from a column, for everything the declared list does not name.

    Seven metrics stayed declared because a person would say them out loud — shortage_count,
    class_i_recall_count, avg_shortage_days. The fourteen that went were the same handful of
    shapes spelled repeatedly (`product_count`, `document_count`, `chunk_count` are one
    aggregate over three tables), and pre-naming a measure per column is what stops scaling
    first.
    """
    model_config = ConfigDict(extra="forbid")

    agg: AggName
    column: MeasureColumn            # "rows" = COUNT(*), the rows of the grain itself
    distinct: bool


class WireQueryPlan(BaseModel):
    """The sampler-facing shape. `QueryPlan` remains the real contract — this exists only
    because two of its fields (`Any` values, `None` order_by) have no constrainable schema.
    Everything this class accepts is re-validated by `QueryPlan` before it goes anywhere."""
    model_config = ConfigDict(extra="forbid")

    # The escape hatch. Everything above this point assumes the question CAN be answered
    # from the catalogue; this is how the model says otherwise, after seeing the column
    # definitions. Without it the only way to express "there is no measure for that" is to
    # return the nearest plan that compiles — which is exactly how a system produces a
    # confident number for a question it cannot answer.
    answerable: bool
    unanswerable_reason: str

    metrics: list[MetricName]
    measures: list[WireMeasure]
    # The table the aggregates range over. "any" means derive it, which is right almost
    # always; name it only to count a CHILD from a PARENT grain (every firm INCLUDING those
    # with none), which is the one shape derivation cannot reach.
    grain: GrainName
    dimensions: list[DimensionName]
    filters: list[WireFilter]
    order_by: OrderBy
    descending: bool
    limit: int
    # True keeps rows with no match on a joined table -- "every firm including those with
    # zero recalls" rather than "firms that have one". Only meaningful when a filter lands
    # on a joined table; inert otherwise.
    include_unmatched: bool
    notes: str

    @model_validator(mode="after")
    def _coherent(self) -> "WireQueryPlan":
        if self.answerable and not self.metrics and not self.measures:
            raise ValueError("an answerable plan must select at least one metric or measure")
        if not self.answerable and not self.unanswerable_reason.strip():
            raise ValueError("declining to answer requires a reason the user can act on")
        return self

    def to_query_plan(self) -> QueryPlan:
        filters = []
        for f in self.filters:
            vals = list(f.values)
            value = vals if f.op in ("in", "not_in") else (vals[0] if vals else "")
            filters.append({"field": f.field.value, "op": f.op, "value": value})
        return QueryPlan(
            metrics=[m.value for m in self.metrics],
            measures=[{"agg": ms.agg.value,
                       "column": "" if ms.column.value == "rows" else ms.column.value,
                       "distinct": ms.distinct} for ms in self.measures],
            grain=self.grain.value,
            dimensions=[d.value for d in self.dimensions],
            filters=filters,
            order_by=self.order_by.value or None,
            descending=self.descending,
            include_unmatched=self.include_unmatched,
            limit=max(1, min(int(self.limit), catalog.MAX_LIMIT)),
        )


SCHEMA = json_schema_for(WireQueryPlan)


_INDEX: catalog_index.CatalogueIndex | None = None


def _index() -> catalog_index.CatalogueIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = catalog_index.CatalogueIndex()
    return _INDEX


def describe_catalogue(question: str | None = None,
                       subjects: list[str] | None = None) -> tuple[str, dict]:
    """The column definitions the model is shown, and a trace of how they were chosen.

    Below `STUFF_BELOW_ENTRIES` this is the whole catalogue, exactly as before — at 69
    entries and ~1.3k cached tokens, slicing could only lose the answer. Above it the
    catalogue no longer fits: 100 tables and 1,000 columns is ~31k tokens on every call, and
    an enterprise layer is ~122k. There `catalog_index` selects a connected subgraph instead.

    A slice can omit the metric a question needed, which the stuffed prompt could not. That
    is survivable only because everything downstream still validates: a missing metric
    produces a refusal, not a wrong number. `eval/run_catalog_index.py` measures the recall
    that failure mode depends on.
    """
    sl = _index().select(question or "", subjects=subjects)
    trace = sl.as_trace()
    trace["subjects"] = list(subjects or [])
    return catalog_index.render(sl), trace


# The text lives in prompts/agents.yaml — see triage/prompts.py for why, and
# `python -m triage.core.prompts sql "<question>"` to see a full assembled request.
SYSTEM = prompts.system("sql")


def build_user_prompt(question: str, resolved: list[tuple[str, str]] | None = None,
                      subjects: list[str] | None = None,
                      established: list[tuple[str, list[str]]] | None = None
                      ) -> tuple[str, dict]:
    catalogue, slice_trace = describe_catalogue(question, subjects)
    parts = [catalogue, f"QUESTION\n{question}"]
    if established:
        # What an upstream node already found, as catalogue dimensions rather than prose.
        # These used to arrive as a rendered table pasted into the question, which asked the
        # model to read an answer out of its own prompt and reinvent the filter from it.
        lines = []
        for dim, values in established:
            shown = ", ".join(f'"{v}"' for v in values[:20])
            more = f" (and {len(values) - 20} more)" if len(values) > 20 else ""
            lines.append(f'  {dim} in [{shown}]{more}')
        parts.append(
            "ESTABLISHED BY AN EARLIER STEP — these are the exact values that step found. "
            "If this question is about them, filter on the named dimension with `in` and "
            "these values; do not re-derive them and do not widen beyond them:\n"
            + "\n".join(lines))
    if resolved:
        lines = "\n".join(f'  "{surface}" -> firm_id = {fid}' for fid, surface in resolved)
        parts.append(
            "RESOLVED ENTITIES — the entity linker already matched these. Filter on "
            "`firm_id` with the id, never on the name text:\n" + lines)
    return "\n\n".join(parts), slice_trace


class SQLAgent:
    """question -> validated QueryPlan -> SQL -> rows, with one repair round.

    `llm` must expose `json(...)` and `chat(...)` — `triage.core.llm.Claude`, or a fake.
    """

    def __init__(self, llm, effort: str | None = None):
        self.llm = llm
        self.effort = effort

    # ---- the deterministic half ------------------------------------------------
    @staticmethod
    def check_resolved_entity_used(plan: QueryPlan,
                                   resolved: list[tuple[str, str]] | None,
                                   question: str = "") -> None:
        """A fifth check, alongside the four in `semantic.py`.

        Those four ask whether a plan is well formed against the SCHEMA. This one asks
        whether it used what the pipeline already worked out — and it exists because the
        prompt asking nicely was demonstrably not enough. Given a resolved
        `FIRM-hospira-inc`, a plan came back filtering `recall_firm LIKE 'Hospira'`, which
        returns 0 for a firm with 161 recalls: the raw column holds "Hospira, Inc., a Pfizer
        Company", and a zero is indistinguishable from a true absence once it reaches the
        answer.

        That is the shape of failure this repo is built to make impossible, so it belongs in
        code rather than in a prompt. The error feeds the repair round, which gets the id.
        """
        if not resolved:
            return
        # Only mentions this NODE is actually about. The executor hands every SQL node the
        # whole conversation's resolved entities, and the planner may legitimately produce a
        # node that does not need one — "how many recalls are there in total" alongside a
        # firm-scoped node. Requiring a filter there would reject a correct plan.
        relevant = {fid for fid, surface in resolved
                    if surface and surface.lower() in (question or "").lower()}
        if not relevant:
            return
        used_ids = {str(f.value) for f in plan.filters if f.field == "firm_id"}
        if used_ids & relevant:
            return
        by_name = sorted({f.field for f in plan.filters} & _NAME_FILTER_COLUMNS)
        wanted = sorted(relevant)
        if by_name:
            problem = f"it filters on {by_name}, which holds raw feed text"
        elif used_ids:
            problem = f"it filters on firm_id {sorted(used_ids)}, a different firm"
        else:
            problem = "it has no firm filter at all, so it counts every firm"
        # Spell out the fix. An earlier version of this message reduced to "filter on
        # firm_id, not on nothing", and the model responded by declining the question
        # outright — a repair hint that cannot be acted on is worse than none.
        raise MalformedPlanError(
            f"the entity linker already resolved the firm named in this question, but "
            f"{problem}. Add this filter exactly: "
            + ", ".join('{"field": "firm_id", "op": "=", "values": ["%s"]}' % w
                        for w in wanted)
            + ". The question is answerable; do not decline it.",
            resolved_ids=wanted, filtered_on=by_name, filtered_ids=sorted(used_ids))

    @staticmethod
    def check_resolved_dimension(plan: QueryPlan) -> None:
        """Grouping by a RAW name column is refused, because it silently answers a different
        question.

        The two sets are NOT the same. For a FILTER, `firm` is also wrong — `firms.name` is
        "Hospira, Inc., a Pfizer Company" and nobody types that, so the id is the only
        reliable key. For a DIMENSION, `firm` is exactly right: it is the resolved company.
        Conflating them made this check reject the correct plan.

        `recall_firm` is whatever string a recall record happened to contain; `firm` is the
        company those strings resolved to. 1,777 observed surface forms collapse into 1,440
        firms and 218 firms had more than one spelling, so a raw grouping splits one company
        across several rows and ranks every piece too low. The result is well formed, plainly
        wrong, and looks entirely plausible.

        This is the workaround for a rule the prompt states plainly and models still break:
        an instruction is a request, and a check is a guarantee. The repair round gets the
        resolved column name and fixes it.
        """
        raw_dims = sorted(set(plan.dimensions) & catalog.RAW_ENTITY_DIMENSIONS)
        if not raw_dims:
            return
        raise MalformedPlanError(
            f"grouping by {raw_dims} uses the raw text a feed published, so one company is "
            f"split across its spellings and each piece ranks too low. Group by `firm` "
            f"instead — it is the resolved company.",
            raw_dimensions=raw_dims)

    @staticmethod
    def _validate_and_compile(raw: dict, con,
                              resolved: list[tuple[str, str]] | None = None,
                              question: str = "") -> tuple[QueryPlan, str, list, dict]:
        """Every layer, in order. Raises the typed error of whichever one refused."""
        try:
            wire = WireQueryPlan.model_validate(raw)
        except ValidationError as e:
            raise MalformedPlanError("plan did not match the catalogue-closed schema",
                                     errors=e.errors(include_url=False)) from e
        if not wire.answerable:
            # Terminal, and NOT a repair candidate: the model looked at every column and
            # said none of them apply. Asking again produces the same answer more expensively.
            raise CapabilityGap(wire.unanswerable_reason.strip(),
                                question_was=wire.notes)
        try:
            plan = wire.to_query_plan()
        except ValidationError as e:
            raise MalformedPlanError("plan failed QueryPlan validation",
                                     errors=e.errors(include_url=False)) from e
        SQLAgent.check_resolved_entity_used(plan, resolved, question)
        SQLAgent.check_resolved_dimension(plan)
        sql, params, meta = compiler.compile(plan)      # semantic checks live in here
        db.explain(sql, params, con)                    # layer 4: compiles but won't run
        return plan, sql, params, meta

    # ---- the model half --------------------------------------------------------
    def run(self, question: str, con, resolved: list[tuple[str, str]] | None = None,
            subjects: list[str] | None = None,
            established: list[tuple[str, list[str]]] | None = None) -> dict:
        user, slice_trace = build_user_prompt(question, resolved, subjects, established)
        trace: dict = {"attempts": [], "catalogue": slice_trace}
        turns = [{"role": "user", "content": user}]

        for attempt in range(MAX_REPAIRS + 1):
            try:
                raw = (self.llm.json(SYSTEM, user, SCHEMA, effort=self.effort) if attempt == 0
                       else self.llm.chat(SYSTEM, turns, SCHEMA, effort=self.effort))
            except Exception as e:
                raise TransientError("The query could not be planned just now.",
                                     detail=f"{type(e).__name__}: {e}") from e
            try:
                plan, sql, params, meta = self._validate_and_compile(
                    raw, con, resolved, question)
            except CapabilityGap:
                raise                                   # not a malformed plan; do not repair
            except (MalformedPlanError, SemanticError) as e:
                trace["attempts"].append({"plan": raw, "rejected_by": e.code,
                                          "reason": e.message})
                if attempt == MAX_REPAIRS:
                    raise
                # Hand the diagnosis back. The layers produce specific errors precisely so
                # this message can be specific — "E_FANOUT_RISK: grouping shortage_count by
                # classification double-counts" is actionable in a way "invalid" is not.
                turns += [
                    {"role": "assistant", "content": json.dumps(raw)},
                    {"role": "user", "content": _repair_message(e)},
                ]
                continue

            rows = db.run(sql, params, con)
            trace.update({"plan": plan.model_dump(mode="json"), "sql": sql, "params": params,
                          "meta": meta, "row_count": len(rows), "notes": raw.get("notes", ""),
                          "repairs": attempt})
            return {"kind": "sql", "rows": rows, "plan": plan, "sql": sql, "trace": trace}

        raise AgentError("unreachable")                 # pragma: no cover


def _repair_message(e: AgentError) -> str:
    detail = ""
    if e.context.get("errors"):
        detail = "\n" + json.dumps(e.context["errors"])[:900]
    elif e.context:
        detail = "\n" + json.dumps({k: v for k, v in e.context.items()}, default=str)[:900]
    return (f"That plan was rejected by {e.code}: {e.message}{detail}\n\n"
            "Return a corrected plan that answers the same question. If the question cannot "
            "be answered within the rules, answer the well-defined part of it instead.")
