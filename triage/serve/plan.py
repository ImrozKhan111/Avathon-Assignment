"""The typed QueryPlan — the object the model fills instead of writing SQL.

Decision 02, made structural: the catalogue is *closed over the type*. A hallucinated metric is
an `Enum` violation; an invented dimension/filter field fails a validator; an unknown key
(`extra="forbid"`) is rejected, not silently ignored. So an entire class of "confident wrong
number" is impossible before the compiler ever runs — caught at parse time, with a repair hint.
"""
from __future__ import annotations
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core import catalog

# Build the metric enum FROM the catalogue → the type literally cannot hold an unknown metric.
MetricName = Enum("MetricName", {m: m for m in catalog.metric_names()}, type=str)
# "any" carries the empty value: an enum member name cannot be "".
GrainName = Enum("GrainName", {**{"any": ""}, **{t: t for t in catalog.TABLES}}, type=str)

_OPS = {"=", "!=", ">", ">=", "<", "<=", "in", "not_in", "like"}


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    op: str = "="
    value: Any

    @field_validator("field")
    @classmethod
    def field_must_exist(cls, v: str) -> str:
        if v not in catalog.FILTERS:
            raise ValueError(
                f"unknown filter field {v!r}; valid: {catalog.near(v, catalog.filter_names())}")
        return v

    @field_validator("op")
    @classmethod
    def op_must_be_known(cls, v: str) -> str:
        if v not in _OPS:
            raise ValueError(f"unknown operator {v!r}; valid: {sorted(_OPS)}")
        return v


class Measure(BaseModel):
    """A measure composed at runtime, rather than named in advance.

    The declared metrics are the ones a person would say out loud. This is everything else:
    an aggregate over a column, which is what makes the catalogue scale past the point where
    a measure can be pre-named for every column worth counting.

    Both parts stay closed — `agg` is a fixed set, `column` a catalogue-qualified name — so
    nothing here can be invented. What a raw pair CANNOT carry is soundness: `SUM(firm_id)`
    compiles and means nothing. `catalog.AGG_ROLES` is what replaces the vouching the closed
    metric list used to do, and an unsound pair fails here, at parse time, like a bad name.
    """
    model_config = ConfigDict(extra="forbid")

    agg: str
    column: str = ""            # empty = COUNT(*), the rows of the grain itself
    distinct: bool = False

    @field_validator("agg")
    @classmethod
    def agg_must_be_known(cls, v: str) -> str:
        if v not in catalog.AGG_ROLES:
            raise ValueError(f"unknown aggregate {v!r}; valid: {list(catalog.AGGS)}")
        return v

    @model_validator(mode="after")
    def sound(self) -> "Measure":
        if not self.column:
            if self.agg != "count" or self.distinct:
                raise ValueError("only a plain `count` may omit the column (it counts rows)")
            return self
        if self.column not in catalog.ROLES:
            raise ValueError(f"unknown column {self.column!r}; valid: "
                             f"{catalog.near(self.column, catalog.measure_columns())}")
        eff = "count_distinct" if (self.agg == "count" and self.distinct) else self.agg
        if self.distinct and self.agg != "count":
            raise ValueError("`distinct` is only meaningful with `count`")
        if not catalog.agg_allowed(eff, self.column):
            raise ValueError(
                f"{eff} is not defined for {self.column!r}, which is a "
                f"{catalog.role(self.column)} column; {catalog.role(self.column)} columns admit "
                f"{sorted(a for a, r in catalog.AGG_ROLES.items() if catalog.role(self.column) in r)}")
        return self

    @property
    def table(self) -> str | None:
        return self.column.split(".", 1)[0] if self.column else None

    @property
    def alias(self) -> str:
        return catalog.measure_alias(
            "count_distinct" if (self.agg == "count" and self.distinct) else self.agg,
            self.column or None)

    def sql(self) -> str:
        if not self.column:
            return "COUNT(*)"
        inner = f"DISTINCT {self.column}" if self.distinct else self.column
        return f"{self.agg.upper()}({inner})"


class QueryPlan(BaseModel):
    """A fully-governed structured query. Everything here resolves to catalogue names; the
    compiler adds no free-form SQL of its own."""
    model_config = ConfigDict(extra="forbid")            # invented keys → ValidationError

    metrics: list[MetricName] = Field(default_factory=list)
    # Composed at runtime. A plan needs at least one of `metrics` or `measures`.
    measures: list[Measure] = Field(default_factory=list)
    # The table the aggregates range over. Usually derivable — a declared metric names it, and
    # a measure's column belongs to one — so "" means derive. It is stated explicitly for the
    # case derivation cannot reach: counting a CHILD from a PARENT grain, which is the only
    # way to ask "every firm and its recall count, including the firms with none".
    grain: str = ""
    dimensions: list[str] = Field(default_factory=list)  # group-by columns (catalogue names)
    filters: list[Filter] = Field(default_factory=list)
    order_by: str | None = None                          # a metric or dimension name
    descending: bool = True
    # Where a filter on a JOINED table is applied. False puts it in WHERE, which drops any
    # row that has no matching child — "firms with a Class I recall". True puts it in the
    # JOIN's ON clause, which keeps them — "every firm, and how many Class I recalls it has,
    # including the zeros". Same filter, different question; nothing else distinguishes them,
    # so it has to be asked for rather than guessed.
    include_unmatched: bool = False
    limit: int = Field(default=catalog.DEFAULT_LIMIT, ge=1, le=catalog.MAX_LIMIT)

    @field_validator("grain")
    @classmethod
    def grain_must_be_a_table(cls, v: str) -> str:
        if v and v not in catalog.TABLES:
            raise ValueError(f"unknown grain {v!r}; valid: {sorted(catalog.TABLES)}")
        return v

    @model_validator(mode="after")
    def must_measure_something(self) -> "QueryPlan":
        if not self.metrics and not self.measures:
            raise ValueError("a plan must select at least one metric or measure")
        return self

    @field_validator("dimensions")
    @classmethod
    def dims_must_resolve(cls, v: list[str]) -> list[str]:
        for d in v:
            if d not in catalog.DIMENSIONS:
                raise ValueError(
                    f"unknown dimension {d!r}; valid: {catalog.near(d, catalog.dimension_names())}")
        return v

    @field_validator("order_by")
    @classmethod
    def order_must_resolve(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return v          # measure aliases are dynamic; checked against the plan below

    @model_validator(mode="after")
    def order_by_must_be_selected(self) -> "QueryPlan":
        """Ordering by something the query does not select is a silent no-op in SQLite, so it
        is checked against what this plan actually produces rather than against the catalogue."""
        if self.order_by is None or self.order_by == "":
            return self
        selectable = (set(catalog.DIMENSIONS) | set(self.metric_strs())
                      | {m.alias for m in self.measures})
        if self.order_by not in selectable:
            raise ValueError(f"cannot order by {self.order_by!r}; this plan selects "
                             f"{sorted(selectable & (set(self.metric_strs()) | {m.alias for m in self.measures}))}"
                             f" and dimensions {sorted(self.dimensions)}")
        return self

    def metric_strs(self) -> list[str]:
        return [m.value if isinstance(m, Enum) else str(m) for m in self.metrics]

    def measure_sql(self) -> list[tuple[str, str]]:
        """(sql, alias) for every measure, deduplicated — the same measure twice is one column."""
        seen, out = set(), []
        for m in self.measures:
            if m.alias in seen:
                continue
            seen.add(m.alias)
            out.append((m.sql(), m.alias))
        return out
