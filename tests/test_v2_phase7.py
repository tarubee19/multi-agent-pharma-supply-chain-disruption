"""Phase 7 tests (brief §10): messages, permissions, isolation, information integrity, routing, bounds, optimiser
reuse, compliance / safety / gateway, planned-vs-executed, fallback, Phase 1-6 integration and regression."""
import ast
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mapsc.agents_v2 import fallback as FB  # noqa: E402
from mapsc.agents_v2.config import OrchestrationConfig  # noqa: E402
from mapsc.agents_v2.llm_config import LLMClient, failing_mock, garbage_mock, mock_llm  # noqa: E402
from mapsc.agents_v2.messages import ExtractedAlert, MessageMeta, OperationalSignal  # noqa: E402
from mapsc.agents_v2.state import RunContext  # noqa: E402
from mapsc.agents_v2.tools import ToolBox  # noqa: E402

DATA = os.path.join(ROOT, "data_v2")
need = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "results/v2/phase4/generator/generator.joblib")), reason="artefacts missing")
I_NET, T0, W_SHORT = 31, 180, 3


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def env():
    from mapsc.closedloop.diagnosis import DurationModel
    from mapsc.closedloop.world import World
    from mapsc.forecast.dataset import load_tables
    from mapsc.forecast.predict import RiskForecaster
    from mapsc.forecast.scenario_adapter import network_twin
    from mapsc.forecast.scenarios import ScenarioGenerator
    from mapsc.prescribe import data as D
    T = load_tables(DATA, "test"); sid = f"test-{I_NET:05d}"
    tb = {k: v[v.scenario_id == sid].reset_index(drop=True) for k, v in T.items()}
    twin = network_twin("test", I_NET)
    return dict(tb=tb, twin=twin, World=World, fc=RiskForecaster.load(os.path.join(ROOT, "results/v2/models/selected")),
                gen=ScenarioGenerator.load(os.path.join(ROOT, "results/v2/phase4/generator")),
                dur=DurationModel(pd.read_parquet(os.path.join(DATA, "train/events.parquet"))),
                kcap=D.build(twin, T0, ({}, {}, {}, {})).links.Kcap.to_numpy())


def make_runner(env, mode="dynamic", llm=None, W=W_SHORT, **cfg):
    from mapsc.agents_v2.runner import MultiAgentRunner
    return MultiAgentRunner(env["World"]("test", I_NET), env["twin"], env["tb"], env["fc"], env["gen"], env["dur"], env["kcap"],
                            cfg=OrchestrationConfig(mode=mode, W=W, **cfg), llm=llm, seed=1000 * I_NET)


@pytest.fixture(scope="module")
def dyn(env):
    r = make_runner(env)
    res = r.run(T0)
    return r, res


def bare_ctx(**kw):
    ctx = RunContext(cfg=OrchestrationConfig(**kw), twin={}, tables={}, fc=None, gen=None, dur=None, kcap=None, llm=LLMClient())
    ctx.t, ctx.t0_hook = 184 + 7, 184
    ctx.plan_in_force = "plan-already-in-force"                 # not a first cycle, not a scheduled review
    return ctx


def alert(ctx, aid, **kw):
    d = dict(alert_id=aid, family="event_report", category="quality_failure", source="supplier notification", text="x",
             entity_text="site EU-03", entity_type="supplier", status_reported="active", event_time=ctx.t - 5, observation_time=ctx.t,
             candidates=["MFR-EU-03"], resolved_node="MFR-EU-03", resolution_confidence=1.0, in_network=True, ambiguous=False,
             is_disruption_report=True, is_early_warning=False, is_closure=False)
    d.update(kw)
    m = ExtractedAlert(meta=ctx.meta("monitoring", evidence=[f"alert:{aid}"], tool="t", available_at=d["observation_time"]), **d)
    ctx.put(m)
    return m


# ------------------------------------------------------------------------------------------------ messages / permissions / isolation
def test_message_schema_validation():
    with pytest.raises(Exception):
        MessageMeta(msg_id="a", run_id="r", cycle=10, producer="monitoring", available_at=11)       # future information
    with pytest.raises(Exception):
        MessageMeta(msg_id="a", run_id="r", cycle=10, producer="intruder", available_at=1)
    ctx = bare_ctx()
    m = alert(ctx, 1)
    assert m.meta.run_id == ctx.run_id and m.kind == "ExtractedAlert"
    other = bare_ctx()
    with pytest.raises(ValueError):
        other.put(m)                                                                             # run isolation


def test_tool_permissions_enforced():
    ctx = bare_ctx()
    with pytest.raises(PermissionError):
        ToolBox("forecasting", ctx).call("solve_lp", None)
    with pytest.raises(PermissionError):
        ToolBox("coordinator", ctx).call("forecast_nodes", 1)
    assert ctx.audit[-1].note == "permission denied"
    assert "solve_lp" in ToolBox("planning", ctx).allowed() and "solve_lp" not in ToolBox("monitoring", ctx).allowed()
    assert ToolBox("audit", ctx).allowed() == [] and ToolBox("compliance", ctx).allowed() == []


def test_runs_isolated(env):
    a, b = make_runner(env, W=1), make_runner(env, W=1)
    assert a.ctx.run_id != b.ctx.run_id and a.ctx.messages is not b.ctx.messages and a.ctx.processed_alerts is not b.ctx.processed_alerts
    a.run(T0)
    assert b.ctx.messages == {} and not b.ctx.processed_alerts


# ------------------------------------------------------------------------------------------------ information integrity
def _imports(path):
    tree = ast.parse(open(path).read()); out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            out.add((n.module or "") + ":" + ",".join(a.name for a in n.names))
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
    return " ".join(out)


def test_agents_never_import_hidden_truth():
    d = os.path.join(ROOT, "mapsc", "agents_v2")
    for f in os.listdir(d):
        if f.endswith(".py"):
            s = _imports(os.path.join(d, f))
            for banned in ("closedloop.world", "closedloop.oracle", "prescribe.evaluation", "labels", "sample_v2", ".world", "oracle"):
                assert banned not in s, f"{f} imports {banned}"


def test_no_hidden_columns_and_asof(env):
    from mapsc.agents_v2.tools import alerts_asof
    ctx = bare_ctx(); ctx.tables = env["tb"]
    a = alerts_asof(ctx, 100, 200)
    assert not any(c.startswith("true_") or c == "entity" for c in a.columns)
    assert (a.observation_time <= 200).all() and (a.observation_time > 100).all()


def test_cycle_messages_respect_availability_and_no_truth(dyn):
    r, res = dyn
    for m in r.ctx.messages.values():
        assert m.meta.available_at <= m.meta.cycle and m.meta.run_id == r.ctx.run_id
        s = m.model_dump_json()
        assert "true_event" not in s and "true_is_false_alarm" not in s


def test_future_rows_do_not_change_first_cycle(env):
    full = make_runner(env, W=1); full.run(T0)
    tb2 = {k: (v[v.observation_time <= 184] if "observation_time" in v.columns else v) for k, v in env["tb"].items()}
    from mapsc.agents_v2.runner import MultiAgentRunner
    cut = MultiAgentRunner(env["World"]("test", I_NET), env["twin"], tb2, env["fc"], env["gen"], env["dur"], env["kcap"],
                           cfg=OrchestrationConfig(mode="dynamic", W=1), seed=1000 * I_NET)
    cut.run(T0)
    assert len(full.ctx.gateway.log) == len(cut.ctx.gateway.log) == 1
    assert np.allclose(full.ctx.gateway.log[0]["m"], cut.ctx.gateway.log[0]["m"])
    assert np.allclose(full.ctx.gateway.log[0]["sigma"], cut.ctx.gateway.log[0]["sigma"])


def test_duplicates_dropped_and_do_not_trigger_planning(env):
    from mapsc.agents_v2.monitoring_agent import MonitoringAgent
    r = make_runner(env, W=1)
    ctx = r.ctx
    W = env["World"]("test", I_NET)
    from mapsc.closedloop.execution import LogPolicy
    pol = LogPolicy(env["twin"], T0, 26, [], env["kcap"]); out = W.run(pol)
    ctx.new_cycle(212, W.observe(out, 212, pol.snap[212]))
    mon = MonitoringAgent(ctx, ToolBox("monitoring", ctx))
    first = mon.run()
    mon.last_t = 205                                                                         # replay the same window
    second = mon.run()
    assert second["alerts"] == [] and second["duplicates"] >= len(first["alerts"])
    ctx2 = bare_ctx()                                                                        # only duplicates -> nothing to do
    act, why = FB.rule_action(ctx2, dict(path=["monitor"]), ["diagnose", "forecast", "audit", "end"])
    assert act in ("end", "diagnose") and (act == "end" or ctx2.of_kind("ExtractedAlert") == [])


# ------------------------------------------------------------------------------------------------ routing
ALLOWED = ["diagnose", "forecast", "audit", "end"]


def test_route_disruption_report_triggers_investigation():
    ctx = bare_ctx(); alert(ctx, 1)
    assert FB.rule_action(ctx, dict(path=["monitor"]), ALLOWED)[0] == "diagnose"


def test_route_ambiguous_alert_triggers_entity_resolution():
    ctx = bare_ctx()
    alert(ctx, 2, family="rumour", category="quality_deviation", is_disruption_report=False, is_early_warning=True, ambiguous=True,
          resolved_node=None, candidates=["MFR-IN-01", "MFR-IN-02"], resolution_confidence=0.0)
    a, why = FB.rule_action(ctx, dict(path=["monitor"]), ALLOWED)
    assert a == "diagnose" and "entity resolution" in why


def test_route_early_warning_only_reassesses_risk():
    ctx = bare_ctx()
    alert(ctx, 3, family="regulatory", category="warning_letter", is_disruption_report=False, is_early_warning=True)
    assert FB.rule_action(ctx, dict(path=["monitor"]), ALLOWED)[0] == "forecast"


def _forecast(ctx, change, high=()):
    from mapsc.agents_v2.messages import RiskForecast
    f = RiskForecast(meta=ctx.meta("forecasting", evidence=["x"], tool="t"), probs={"MFR-EU-03": {30: 0.05}}, raw={}, excluded_active=[],
                     high_risk=list(high), max_abs_change_30=change)
    ctx.prev_forecast_msg, ctx.forecast_msg = ctx.forecast_msg, ctx.put(f); ctx.forecast_cycle = ctx.t


def _plan_in_force(ctx, diag_msg):
    from mapsc.agents_v2.messages import PlanProposal
    p = PlanProposal(meta=ctx.meta("planning", evidence=[diag_msg], tool="t"), plan_hash="h", decision_day=ctx.t, state_digest="d",
                     scenario_msg="s", m=[1.0], sigma=[1.0], objective=0.0, expected_cost=0.0, cvar=None, solver_status=0,
                     solver_message="", runtime_s=0.0, planned_unmet_next=0.0, planned_inventory_next=[0.0])
    ctx.plan_in_force = ctx.put(p)


def test_route_material_risk_triggers_scenarios_and_immaterial_does_not():
    for change, expect in ((0.05, "scenarios"), (0.001, None)):
        ctx = bare_ctx()
        alert(ctx, 3, family="regulatory", category="warning_letter", is_disruption_report=False, is_early_warning=True)
        prev = ctx.meta("forecasting", evidence=["x"], tool="t")
        _forecast(ctx, None); _forecast(ctx, change)
        ctx.diag_cycle = ctx.t
        from mapsc.agents_v2.messages import Diagnosis
        ctx.diag_msg = ctx.put(Diagnosis(meta=ctx.meta("diagnosis", evidence=["x"], tool="t"), events=[], active_nodes=[], inactive_links=[],
                                         unresolved_reports=0, state_digest="d", n_branches=1))
        _plan_in_force(ctx, ctx.diag_msg)
        allowed = ["forecast", "scenarios", "audit", "end"]
        a, _ = FB.rule_action(ctx, dict(path=["monitor", "forecast"]), allowed)
        if expect:
            assert a == "scenarios"
        else:
            assert a in ("audit", "end")


def test_route_material_scenario_change_triggers_plan():
    from mapsc.agents_v2.messages import ScenarioSet
    for change, expect in ((0.02, "plan"), (0.0001, "audit")):
        ctx = bare_ctx()
        alert(ctx, 3, family="regulatory", category="warning_letter", is_disruption_report=False, is_early_warning=True)
        ctx.plan_in_force = "dummy"
        ctx.scen_cycle = ctx.t
        ctx.scen_msg = ctx.put(ScenarioSet(meta=ctx.meta("scenario", evidence=["x"], tool="t"), n_scenarios=3, n_branches=1, weight_sum=1.0,
                                           weight_min=0.1, mass_disruptive=0.2, exp_avail_loss=0.03, top=[], probability_mode="nominal",
                                           seed=1, change_vs_plan=change))
        ctx.forecast_cycle = ctx.t
        assert FB.rule_action(ctx, dict(path=["monitor"]), ["plan", "audit", "end"])[0] == expect


def test_route_confirmed_disruption_leads_to_recovery_plan(dyn):
    r, res = dyn
    first = r.ctx.trace[0]                                        # day 184: IN-02 regulatory action reported (day 176)
    assert first["path"][:3] == ["monitor", "coordinator", "diagnose"] and "execute" in first["path"]
    d = [m for m in r.ctx.of_kind("Diagnosis") if m.meta.cycle == first["t"]][0]
    assert "MFR-IN-02" in d.active_nodes


def test_route_quiet_cycle_ends_without_optimisation(dyn):
    r, res = dyn
    quiet = [x for x in r.ctx.trace if x["path"] == ["monitor", "coordinator"]]
    assert quiet and all(not x["executed"] and x["tool_calls"] <= 2 for x in quiet)


def test_budget_and_termination(env):
    r = make_runner(env, W=1, max_tool_calls=4)
    res = r.run(T0)
    rec = r.ctx.trace[0]
    assert rec["path"][-1] == "audit" and rec["tool_calls"] <= 4 and not rec["executed"]
    assert len(rec["path"]) < r.ctx.cfg.recursion_limit


# ------------------------------------------------------------------------------------------------ optimisation / compliance / safety
def test_planner_calls_existing_optimiser_and_copies_its_numbers(env, monkeypatch):
    from mapsc.agents_v2 import tools as TL
    calls = []
    orig = TL.REGISTRY["solve_lp"]

    def spy(ctx, pdata, fixed=None):
        r = orig[0](ctx, pdata, fixed); calls.append(r); return r
    monkeypatch.setitem(TL.REGISTRY, "solve_lp", (spy, orig[1]))
    r = make_runner(env, W=1); r.run(T0)
    p = r.ctx.of_kind("PlanProposal")[0]
    assert calls and np.allclose(p.m, calls[0].m) and np.allclose(p.sigma, calls[0].sigma) and p.objective == calls[0].objective


@pytest.fixture(scope="module")
def planned(env):
    """Runner stopped right after a plan proposal (compliance / safety inputs)."""
    r = make_runner(env, W=1); r.run(T0)
    ctx = r.ctx
    return r, ctx.of_kind("PlanProposal")[0], ctx.plan_pdata


def test_compliance_rejects_hold_inactive_and_unapproved(planned):
    r, p, pd_ = planned
    ctx = r.ctx
    q = p.model_copy(deep=True)
    L = pd_.links
    j = int(np.argmin(L.share0.to_numpy()))                                   # a link that can still be increased
    held0 = list(ctx.state.known["held"])
    ctx.state.known["held"] = sorted(set(held0) | {L.mfr.iat[j]})
    s = np.array(q.sigma); s[j] = min(1.0, L.share0.iat[j] + 0.3); q.sigma = s.tolist()
    q.extra_allocations = [dict(product=0, site="MFR-US-01", share=0.2)]
    try:
        res = r.compliance.check(q, pd_)
    finally:
        ctx.state.known["held"] = held0
    rules = {v["rule"] for v in res.violations}
    assert not res.approved and "R2_regulatory_hold" in rules and "R1_approved_source" in rules
    assert "not real-world regulatory compliance" in res.rules_note


def test_safety_rejects_infeasible_and_stale_plans(planned):
    r, p, pd_ = planned
    ctx = r.ctx
    comp = r.compliance.check(p, pd_)
    bad = p.model_copy(deep=True); bad.sigma = [x * 0.5 for x in bad.sigma]; bad._weights_check = p._weights_check
    sr = r.safety.validate(bad, comp, pd_)
    assert not sr.approved and not sr.checks["shares_valid"] and not sr.checks["plan_hash"]
    stale = p.model_copy(deep=True); stale.decision_day = ctx.t - 7; stale._weights_check = p._weights_check
    assert not r.safety.validate(stale, comp, pd_).checks["fresh_day"]
    big = p.model_copy(deep=True); big.m = [5.0] * len(p.m); big._weights_check = p._weights_check
    assert not r.safety.validate(big, comp, pd_).checks["stock_mult_range"]


def test_gateway_only_executes_authorised_fresh_plans(planned):
    from mapsc.agents_v2.safety_agent import UnauthorisedExecution
    r, p, pd_ = planned
    ctx = r.ctx
    n0 = len(ctx.gateway.log)
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(None, p, pd_)                                               # no authorisation
    used = [m for m in ctx.of_kind("ExecutionAuthorisation")][0]
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(used, p, pd_)                                               # single-use
    comp = r.compliance.check(p, pd_); sr = r.safety.validate(p, comp, pd_)
    assert sr.approved
    auth = r.safety.authorise(p, sr)
    tampered = p.model_copy(deep=True); tampered.m = [x + 0.5 for x in p.m]
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(auth, tampered, pd_)                                        # plan changed after approval
    forged = auth.model_copy(deep=True); forged.token = "0" * 64
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(forged, p, pd_)
    ctx.t += 7
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(auth, p, pd_)                                               # stale
    ctx.t -= 7
    assert len(ctx.gateway.log) == n0
    bad = p.model_copy(deep=True); bad.sigma = [0.0] * len(p.sigma)
    with pytest.raises(Exception):
        r.safety.authorise(bad, r.safety.validate(bad, comp, pd_))


def test_invalid_plan_is_rejected_in_the_graph_and_never_executed(env):
    r = make_runner(env, W=1)
    r.inject_extra = [dict(product=0, site="MFR-US-01", share=0.3)]                    # out-of-network proposal
    r.run(T0)
    comps = r.ctx.of_kind("ComplianceResult")
    assert not comps[0].approved and any(v["rule"] == "R1_approved_source" for v in comps[0].violations)
    assert all(e["plan_hash"] != comps[0].plan_hash for e in r.ctx.gateway.log)        # rejected plan never committed
    r2 = make_runner(env, W=1)
    r2.tamper = lambda p: (lambda q: (setattr(q, "m", [9.0] * len(q.m)), q)[1])(p.model_copy(deep=True)) if p else p
    r2.run(T0)
    assert r2.ctx.gateway.log == [] and any(not s.approved for s in r2.ctx.of_kind("SafetyResult"))


def test_planned_and_executed_recorded_separately(dyn):
    r, res = dyn
    p = r.ctx.of_kind("PlanProposal")[0]
    assert np.isfinite(p.planned_unmet_next) and p.meta.status == "predicted"
    rec = r.ctx.gateway.records[0]
    assert rec.executed_actions.get("stock_mult") and rec.meta.status == "confirmed"
    out = res["out"]
    lp = np.array([L["product"] for L in r.world.sc["links"]])
    R = np.zeros_like(out["product"]["inventory"]); np.add.at(R, lp, out["link"]["receipts"])
    I, d = out["product"]["inventory"], out["product"]["dispensed"]
    assert np.abs(I[:, 1:] - (I[:, :-1] + R[:, 1:] - d[:, 1:])).max() < 1e-3 * max(1, I.max())


def test_traceability_of_executed_decisions(dyn):
    r, _ = dyn
    for e in r.ctx.gateway.records:
        auth = r.ctx.get(next(x for x in e.meta.evidence if ":safety:" in x))
        plan = r.ctx.get(next(x for x in e.meta.evidence if ":planning:" in x))
        assert auth.plan_hash == plan.plan_hash == e.plan_hash
        scen = r.ctx.get(plan.scenario_msg)
        assert scen is not None and scen.kind == "ScenarioSet"
        assert any(r.ctx.get(x) is not None and r.ctx.get(x).kind == "RiskForecast" for x in scen.meta.evidence)
        assert any(r.ctx.get(x) is not None and r.ctx.get(x).kind == "Diagnosis" for x in scen.meta.evidence)
    reps = r.ctx.of_kind("DecisionReport")
    assert reps and all(x.facts is not None and x.assumptions for x in reps)


# ------------------------------------------------------------------------------------------------ LLM boundaries / fallback
def test_llm_unavailable_and_garbage_fall_back_to_rules(env):
    from mapsc.agents_v2.llm_config import LLMUnavailable, parse_json_choice
    c = LLMClient(provider="none")
    with pytest.raises(LLMUnavailable):
        c.complete("coordinator", "route", "s", "p")
    with pytest.raises(ValueError):
        parse_json_choice(garbage_mock("a", "route", "{}"), "action", {"plan"})
    a = make_runner(env, mode="dynamic", W=W_SHORT); a.run(T0)
    b = make_runner(env, mode="hybrid", W=W_SHORT, llm=LLMClient(provider="mock", model="failing", mock_fn=failing_mock)); b.run(T0)
    srcs = {d.source for d in b.ctx.decisions}
    assert srcs == {"fallback"}
    assert len(a.ctx.gateway.log) == len(b.ctx.gateway.log)
    for x, y in zip(a.ctx.gateway.log, b.ctx.gateway.log):
        assert x["day"] == y["day"] and np.allclose(x["m"], y["m"]) and np.allclose(x["sigma"], y["sigma"])
    assert b.ctx.llm.usage()["failed"] > 0 and b.ctx.llm.usage()["ok"] == 0


def test_llm_choices_restricted_to_enumerated_options(env):
    from mapsc.agents_v2.monitoring_agent import MonitoringAgent
    ctx = bare_ctx(mode="hybrid")
    ctx.llm = LLMClient(provider="mock", model="m", mock_fn=lambda a, p, x: json.dumps(dict(candidate="MFR-XX-99", event_type="x")))
    m = MonitoringAgent(ctx, ToolBox("monitoring", ctx), use_llm=True)
    a = alert(ctx, 9, ambiguous=True, resolved_node=None, candidates=["MFR-IN-01", "MFR-IN-02"])
    out = m._interpret(a)
    assert out["candidate"] == "unknown" and out["source"] == "fallback"                 # invented site rejected
    from mapsc.agents_v2.audit_agent import AuditAgent
    ctx.llm = LLMClient(provider="mock", model="m", mock_fn=lambda a, p, x: "Shortage risk is 97% so buy 5000 units.")
    rep = AuditAgent(ctx, use_llm=True).run(dict(path=["monitor", "coordinator", "audit"]))
    assert rep.narrative_source == "llm_rejected_fallback" and "97" not in rep.narrative


def test_hybrid_mock_run_records_llm_usage(env):
    r = make_runner(env, mode="hybrid", W=2, llm=LLMClient(provider="mock", model="mock-v1", mock_fn=mock_llm))
    r.run(T0)
    u = r.ctx.llm.usage()
    assert u["calls"] > 0 and u["ok"] == u["calls"] and u["tokens_estimated"]
    assert all(d.source == "llm" for d in r.ctx.decisions)
    assert r.ctx.llm.describe()["key_present"] is False


# ------------------------------------------------------------------------------------------------ integration / regression
def test_forecasting_agent_matches_phase4_node_risk(env):
    from mapsc.agents_v2.tools import forecast_nodes
    ctx = bare_ctx(); ctx.tables, ctx.twin, ctx.fc = env["tb"], env["twin"], env["fc"]
    probs, raw, _ = forecast_nodes(ctx, 212)
    R = env["gen"].node_risk(env["tb"], 212, env["fc"])[0].set_index("node_id")
    for n, p in probs.items():
        for H in (7, 14, 30, 60):
            assert abs(p[H] - R.loc[n, f"p_cal_monotone_{H}"]) < 1e-12


def test_phase6_baseline_still_callable(env):
    from mapsc.closedloop.engine import ClosedLoopConfig, run_closed_loop
    r = run_closed_loop(env["World"]("test", I_NET), env["twin"], env["tb"], env["fc"], env["gen"], env["dur"],
                        ClosedLoopConfig(W=2, seed=1000 * I_NET), T0, env["kcap"])
    assert len(r["log"]) >= 1 and r["recs"][0]["solver_status"] == 0


def test_phases_1_to_6_unchanged():
    paths = ["mapsc/sim", "mapsc/sim2", "mapsc/forecast", "mapsc/prescribe", "mapsc/closedloop", "mapsc/piml.py", "mapsc/agents",
             "mapsc/orchestrator.py", "mapsc/planning.py", "docs/v2/PHASE6_REPORT.md", "docs/v2/PHASE6_DESIGN.md", "results/v2/phase6",
             "results/v2/phase5", "results/v2/phase4", "results/v2/models", "experiments/v2_p6_experiments.py", "tests/test_v2_phase6.py",
             "tests/test_v2_prescribe.py"]
    r = subprocess.run(["git", "diff", "--stat", "v2-phase6", "--"] + paths, cwd=ROOT, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        pytest.skip("tag v2-phase6 not available")
    assert r.stdout.strip() == "", r.stdout
