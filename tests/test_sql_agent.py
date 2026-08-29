"""The SQL query plan generator and the four layers it cannot talk its way past.

The point of this node is that the model's output is the LEAST trusted thing in it. So the
tests are mostly about what happens to bad plans: a hallucinated metric, a plan that mixes
two grains, one that double-counts through a fan-out join, one that compares a date column
to a company name. Each has a layer that refuses it, and each refusal has to come back as
its own typed error — because the repair message is built from that error, and "invalid" is
not something a model can act on.
"""
import pytest

from triage.serve.sql_agent import SQLAgent, WireQueryPlan, describe_catalogue
from triage.core.errors import MalformedPlanError, SemanticError, TransientError

from conftest import ScriptedLLM, wire_plan


# ---------------------------------------------------------------- the wire model
def test_scalar_filters_collapse_out_of_the_list():
    """`values` is always a list because `QueryPlan.Filter.value` is `Any`, which has no
    schema the sampler can be constrained by. The collapse back has to be exact or every
    `=` filter silently becomes a comparison against a one-element list."""
    p = WireQueryPlan.model_validate(
        wire_plan(["shortage_count"], filters=[("firm_id", "=", ["FIRM-x"])])).to_query_plan()
    assert p.filters[0].value == "FIRM-x"


def test_set_operators_keep_the_list():
    p = WireQueryPlan.model_validate(
        wire_plan(["recall_count"],
                  filters=[("classification", "in", ["Class I", "Class II"])])).to_query_plan()
    assert p.filters[0].value == ["Class I", "Class II"]


def test_empty_order_by_becomes_none_not_the_empty_string():
    """`QueryPlan.order_by` validates against the catalogue, so "" would be rejected as an
    unknown column. The sampler cannot emit null, hence the sentinel."""
    assert WireQueryPlan.model_validate(wire_plan(["recall_count"])).to_query_plan().order_by is None


def test_limit_is_clamped_to_the_query_plan_bounds():
    assert WireQueryPlan.model_validate(
        wire_plan(["recall_count"], limit=99999)).to_query_plan().limit == 1000
    assert WireQueryPlan.model_validate(
        wire_plan(["recall_count"], limit=0)).to_query_plan().limit == 1


def test_a_hallucinated_metric_cannot_be_constructed():
    """Closed over the catalogue at the type level, exactly as `plan.py` promises. This is
    the class of error that never reaches the compiler at all."""
    with pytest.raises(Exception):
        WireQueryPlan.model_validate(wire_plan(["revenue_growth"]))


def test_a_hallucinated_filter_field_cannot_be_constructed():
    with pytest.raises(Exception):
        WireQueryPlan.model_validate(
            wire_plan(["shortage_count"], filters=[("ceo_name", "=", ["x"])]))


# ---------------------------------------------------------------- the catalogue prompt
def test_the_catalogue_prompt_is_generated_from_catalog_py():
    """This is the node that DOES get column definitions — and it gets them derived, so a
    new metric is reachable from natural language the moment it is added."""
    from triage.core import catalog
    desc, trace = describe_catalogue()
    assert trace["stuffed"] is True          # 69 entries: below the slicing threshold
    for name in catalog.METRICS:
        assert name in desc
    for name, col in catalog.FILTERS.items():
        assert name in desc and col in desc


def test_a_small_catalogue_is_still_stuffed_not_sliced():
    """Turning retrieval on must not change behaviour for anyone whose catalogue still fits.
    Slicing has a failure mode stuffing does not — it can omit the needed metric — so it is
    only worth paying above the size where stuffing stops being possible."""
    _desc, trace = describe_catalogue("how many recalls does Hospira have")
    assert trace["stuffed"] is True
    assert trace["grain"] is None            # no grain was chosen; nothing was dropped


# ---------------------------------------------------------------- the layers
def test_a_valid_plan_compiles_and_runs(con):
    llm = ScriptedLLM(wire_plan(["shortage_count"], filters=[("firm_id", "=", ["FIRM-hospira-inc"])],
                                limit=1))
    out = SQLAgent(llm).run("how many shortages does Hospira have", con)
    assert out["kind"] == "sql"
    assert "shortage_count" in out["rows"][0]
    assert out["trace"]["repairs"] == 0
    assert "?" in out["sql"]                       # the value is bound, never interpolated


def test_mixed_grains_are_refused_by_the_semantic_layer(con):
    """Shortages and recalls are siblings with no key between them. The schema cannot see
    this — both metrics exist — so it takes a check that knows about grain."""
    bad = wire_plan(["shortage_count", "recall_count"])
    llm = ScriptedLLM(bad, bad)                    # refuse the repair too, to reach the raise
    with pytest.raises(SemanticError):
        SQLAgent(llm).run("shortages and recalls", con)


def test_a_rejected_plan_is_repaired_once_with_the_reason_fed_back(con):
    """`plan.py` promises a repair hint. A validation error nobody hands back is a wasted
    diagnosis — so the second attempt must actually receive the first one's failure."""
    llm = ScriptedLLM(wire_plan(["shortage_count", "recall_count"]),      # rejected
                      wire_plan(["shortage_count"], limit=5))            # corrected
    out = SQLAgent(llm).run("shortages and recalls", con)
    assert out["trace"]["repairs"] == 1
    assert llm.calls[1]["kind"] == "chat"
    repair_turn = llm.calls[1]["payload"][-1]["content"]
    assert "E_" in repair_turn                      # the typed code reached the model
    assert llm.calls[1]["payload"][1]["role"] == "assistant"   # it can see its own bad plan


def test_the_repair_round_happens_at_most_once(con):
    bad = wire_plan(["shortage_count", "recall_count"])
    llm = ScriptedLLM(bad, bad)
    with pytest.raises(SemanticError):
        SQLAgent(llm).run("q", con)
    assert len(llm.calls) == 2                      # not an unbounded retry loop


def test_every_rejected_attempt_is_kept_in_the_trace(con):
    llm = ScriptedLLM(wire_plan(["shortage_count", "recall_count"]),
                      wire_plan(["shortage_count"]))
    out = SQLAgent(llm).run("q", con)
    assert len(out["trace"]["attempts"]) == 1
    assert out["trace"]["attempts"][0]["rejected_by"].startswith("E_")


def test_malformed_output_is_a_malformed_plan_error(con):
    llm = ScriptedLLM({"metrics": ["nope"]}, {"metrics": ["nope"]})
    with pytest.raises(MalformedPlanError):
        SQLAgent(llm).run("q", con)


def test_transport_failure_is_transient_not_a_bad_plan(con):
    llm = ScriptedLLM(raises=RuntimeError("connection reset"))
    with pytest.raises(TransientError):
        SQLAgent(llm).run("q", con)


# ---------------------------------------------------------------- entity handoff
# The fifth check. The other four ask whether a plan is well formed against the schema; this
# asks whether it used what the pipeline already worked out. It exists because asking in the
# prompt was demonstrably not enough — a real plan came back filtering
# `recall_firm LIKE 'Hospira'`, which returns 0 for a firm with 161 recalls.
RESOLVED = [("FIRM-hospira-inc", "hospira")]


def test_resolved_entities_are_offered_as_ids_in_the_prompt(con):
    llm = ScriptedLLM(wire_plan(["shortage_count"],
                                filters=[("firm_id", "=", ["FIRM-hospira-inc"])]))
    SQLAgent(llm).run("how many shortages does Hospira have", con, resolved=RESOLVED)
    sent = llm.calls[0]["payload"]
    assert "FIRM-hospira-inc" in sent and "firm_id" in sent


def test_filtering_on_a_name_column_instead_of_the_resolved_id_is_rejected(con):
    """The bug in full: no feed writes the bare name people use, so `recall_firm =
    'Hospira'` matches zero rows — and a zero is indistinguishable from a true absence by
    the time it reaches the answer."""
    bad = wire_plan(["recall_count"], filters=[("recall_firm", "like", ["Hospira"])])
    llm = ScriptedLLM(bad, bad)
    with pytest.raises(MalformedPlanError, match="firm_id"):
        SQLAgent(llm).run("how many recalls does Hospira have", con, resolved=RESOLVED)


def test_a_plan_with_no_entity_filter_at_all_is_rejected_when_one_was_resolved(con):
    """Dropping the filter answers a different, larger question and looks entirely
    plausible: a corpus-wide count where a firm-scoped one was asked for."""
    bad = wire_plan(["recall_count"])
    llm = ScriptedLLM(bad, bad)
    with pytest.raises(MalformedPlanError):
        SQLAgent(llm).run("how many recalls does Hospira have", con, resolved=RESOLVED)


def test_using_the_resolved_id_passes(con):
    llm = ScriptedLLM(wire_plan(["recall_count"],
                                filters=[("firm_id", "=", ["FIRM-hospira-inc"])]))
    out = SQLAgent(llm).run("how many recalls does Hospira have", con, resolved=RESOLVED)
    assert out["rows"][0]["recall_count"] > 0


def test_a_different_firm_id_does_not_satisfy_the_check(con):
    """Filtering on SOME id is not the same as filtering on the one that was resolved."""
    bad = wire_plan(["recall_count"], filters=[("firm_id", "=", ["FIRM-teva-pharmaceuticals"])])
    llm = ScriptedLLM(bad, bad)
    with pytest.raises(MalformedPlanError):
        SQLAgent(llm).run("how many recalls does Hospira have", con, resolved=RESOLVED)


def test_the_check_is_inert_when_nothing_was_resolved(con):
    """A question naming no entity must not be forced to filter on one."""
    llm = ScriptedLLM(wire_plan(["recall_count"]))
    assert SQLAgent(llm).run("how many recalls are there", con, resolved=None)


def test_a_node_that_does_not_name_the_entity_is_not_forced_to_filter_on_it(con):
    """The executor hands EVERY sql node the conversation's resolved entities, and the
    planner may legitimately emit a node that does not need one — a corpus-wide total
    alongside a firm-scoped count. Enforcing the filter there would reject a correct plan,
    so the check keys on whether this node's own question names the mention."""
    llm = ScriptedLLM(wire_plan(["recall_count"]))
    assert SQLAgent(llm).run("how many recalls are there in total", con, resolved=RESOLVED)


def test_the_rejection_is_repaired_with_the_id_fed_back(con):
    """The error carries the resolved ids, so the repair round has what it needs."""
    llm = ScriptedLLM(wire_plan(["recall_count"], filters=[("recall_firm", "like", ["Hospira"])]),
                      wire_plan(["recall_count"], filters=[("firm_id", "=", ["FIRM-hospira-inc"])]))
    out = SQLAgent(llm).run("how many recalls does Hospira have", con, resolved=RESOLVED)
    assert out["trace"]["repairs"] == 1
    assert "FIRM-hospira-inc" in llm.calls[1]["payload"][-1]["content"]


# ---------------------------------------------------------------- raw vs resolved grouping
def test_grouping_by_a_raw_name_column_is_rejected(con):
    """The workaround for a rule the prompt states plainly and models still break. An
    instruction is a request; a check is a guarantee. `recall_firm` is whatever string each
    record contained — 1,777 surface forms across 1,440 firms — so a raw grouping splits one
    company across rows and ranks each piece too low. Well formed, plainly wrong, plausible
    looking, and invisible to every other layer."""
    bad = wire_plan(["recall_count"], dimensions=["recall_firm"])
    llm = ScriptedLLM(bad, bad)
    with pytest.raises(MalformedPlanError, match="firm"):
        SQLAgent(llm).run("Class I recalls by firm", con)


def test_grouping_by_the_resolved_firm_passes(con):
    llm = ScriptedLLM(wire_plan(["recall_count"], dimensions=["firm"], limit=25))
    out = SQLAgent(llm).run("recalls by firm", con)
    assert "firm" in out["rows"][0]


def test_the_rejection_names_the_column_to_use_instead(con):
    """A repair hint that cannot be acted on is worse than none — an earlier version of the
    entity message reduced to "filter on firm_id, not on nothing", and the model responded
    by declining an answerable question outright."""
    bad = wire_plan(["recall_count"], dimensions=["recall_firm"])
    good = wire_plan(["recall_count"], dimensions=["firm"], limit=25)
    llm = ScriptedLLM(bad, good)
    out = SQLAgent(llm).run("recalls by firm", con)
    assert out["trace"]["repairs"] == 1
    assert "`firm`" in llm.calls[1]["payload"][-1]["content"]


def test_a_raw_dimension_is_refused_even_with_no_entity_resolved(con):
    """The two checks are independent: this one is about the grouping being meaningful, not
    about a mention being honoured."""
    bad = wire_plan(["recall_count"], dimensions=["registrant"])
    llm = ScriptedLLM(bad, bad)
    with pytest.raises(MalformedPlanError):
        SQLAgent(llm).run("documents by registrant", con, resolved=None)


def test_the_worked_examples_show_the_resolved_column(con):
    """Few-shots live in the system block so they are cached, and they must demonstrate the
    rule rather than only state it — the failing case was exactly 'Class I recalls by firm'."""
    from triage.serve.sql_agent import SYSTEM
    assert "WORKED EXAMPLES" in SYSTEM
    assert '"dimensions": ["firm"]' in SYSTEM
    assert '"field": "firm_id"' in SYSTEM
    assert '"answerable": false' in SYSTEM          # declining is demonstrated too
