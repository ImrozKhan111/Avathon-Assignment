"""The typed QueryPlan — the object the model fills instead of writing SQL.

Decision 02, made structural: the catalogue is *closed over the type*. A hallucinated metric is
an `Enum` violation; an invented dimension/filter field fails a validator; an unknown key
(`extra="forbid"`) is rejected, not silently ignored. So an entire class of "confident wrong
number" is impossible before the compiler ever runs — caught at parse time, with a repair hint.
"""
from __future__ import annotations
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import catalog

# Build the metric enum FROM the catalogue → the type literally cannot hold an unknown metric.
MetricName = Enum("MetricName", {m: m for m in catalog.metric_names()}, type=str)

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


class QueryPlan(BaseModel):
    """A fully-governed structured query. Everything here resolves to catalogue names; the
    compiler adds no free-form SQL of its own."""
    model_config = ConfigDict(extra="forbid")            # invented keys → ValidationError

    metrics: list[MetricName] = Field(min_length=1)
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
    limit: int = Field(default=100, ge=1, le=1000)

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
        if v not in catalog.DIMENSIONS and v not in catalog.METRICS:
            raise ValueError(f"unknown order_by {v!r}; must be a metric or dimension name")
        return v

    def metric_strs(self) -> list[str]:
        return [m.value if isinstance(m, Enum) else str(m) for m in self.metrics]
