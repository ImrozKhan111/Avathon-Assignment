"""Known-bad plans → the SPECIFIC error code. One-to-one with the error taxonomy — these are
the failures schema validation cannot catch, which is exactly where confident wrong numbers
come from."""
import pytest
from pydantic import ValidationError

from triage.plan import QueryPlan
from triage import compiler, semantic
from triage.errors import FanoutError, FilterTypeError, SemanticError, NoJoinPathError


def test_fanout_is_refused_not_double_counted():
    # total_spend aggregates purchase_orders; filtering by a shipments column forces a 1:many
    # join that would multiply each PO's spend by its shipment count → refuse with the path.
    plan = QueryPlan(metrics=["total_spend"], filters=[{"field": "on_time", "op": "=", "value": 1}])
    with pytest.raises(FanoutError) as e:
        compiler.compile(plan)
    assert e.value.code == "E_FANOUT_RISK"
    assert "shipments" in str(e.value)


def test_multiple_grains_cannot_combine():
    # on_time_rate lives on shipments, po_count on purchase_orders — different grains
    plan = QueryPlan(metrics=["on_time_rate", "po_count"])
    with pytest.raises(SemanticError) as e:
        compiler.compile(plan)
    assert "grain" in str(e.value).lower()


def test_filter_type_mismatch():
    plan = QueryPlan(metrics=["shipment_count"],
                     filters=[{"field": "days_late", "op": ">", "value": "Kraylon"}])
    with pytest.raises(FilterTypeError) as e:
        compiler.compile(plan)
    assert e.value.code == "E_FILTER_TYPE"


def test_hallucinated_metric_rejected_at_parse_time():
    # not even a compiler concern — the type can't hold it
    with pytest.raises(ValidationError):
        QueryPlan(metrics=["total_revenue"])


def test_unknown_dimension_rejected_with_hint():
    with pytest.raises(ValidationError) as e:
        QueryPlan(metrics=["on_time_rate"], dimensions=["spend"])
    assert "unknown dimension" in str(e.value)


def test_extra_key_forbidden_not_ignored():
    # a model inventing a "having" key must ERROR, not be silently dropped
    with pytest.raises(ValidationError):
        QueryPlan(metrics=["on_time_rate"], having="x > 5")


def test_citation_existence_check():
    retrieved = ["AGR-SUP-0001#c2", "AGR-SUP-0001#c4"]
    assert semantic.check_citations(["AGR-SUP-0001#c2"], retrieved) == []          # grounded
    assert semantic.check_citations(["AGR-SUP-0001#c9"], retrieved) == ["AGR-SUP-0001#c9"]  # hallucinated
