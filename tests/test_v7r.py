"""
Phase 7R tests: two-workflow architecture (parallel specialists, evidence handling, as-of discipline, probability
provenance, LLM guard, reports, preparedness ledger, workflow separation, observable-only confirmation, recovery from
the latest state, safety / compliance / authorisation, plan-vs-execution consistency) + preservation of Phase 7.
Uses the existing v2 test split (no data regeneration).
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytestmark = pytest.mark.skipif(not os.path.exists("data_v2/test/alerts_v2.parquet"), reason="v2 data not generated")

from mapsc.agents_v2 import recovery_lp as RL  # noqa: E402
from mapsc.agents_v2.config import V7RConfig  # noqa: E402
from mapsc.agents_v2.confirmation import ConfirmationAgent  # noqa: E402
from mapsc.agents_v2.graph_v7r import V7RRunner  # noqa: E402
from mapsc.agents_v2.llm_config import LLMClient  # noqa: E402
from mapsc.agents_v2.recovery_exec import RecoveryPolicy  # noqa: E402
from mapsc.agents_v2.risk_assessment_agent import validate_narrative  # noqa: E402
from mapsc.agents_v2.safety_agent import UnauthorisedExecution  # noqa: E402
from mapsc.agents_v2.specialists import SpecialistTools, WeatherSpecialist, aggregate  # noqa: E402
from mapsc.closedloop import reopt as RO  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel, diagnose  # noqa: E402
from mapsc.closedloop.engine import HOOK_PHASE  # noqa: E402
from mapsc.closedloop.execution import LogPolicy  # noqa: E402
from mapsc.closedloop.state import build_state  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.prescribe import data as D  # noqa: E402

try:
    import torch
    torch.set_num_threads(1)
except Exception:  # noqa: BLE001
    pass

_G = {}


def G():
    if not _G:
        _G["T"] = load_tables("data_v2", "test")
        _G["fc"] = RiskForecaster.load("results/v2/models/selected")
        _G["dur"] = DurationModel(pd.read_parquet("data_v2/train/events.parquet"))
    return _G


def tables(i):
    sid = f"test-{i:05d}"
    return {k: v[v.scenario_id == sid] for k, v in G()["T"].items()}


def runner(i=1, W=2, policy="high_risk", tb=None, fc=None, llm=None, **kw):
    cfg = V7RConfig(W=W, human_policy=policy, **kw)
    return V7RRunner(World("test", i), network_twin("test", i), tb if tb is not None else tables(i), fc or G()["fc"], G()["dur"],
                     cfg=cfg, network_index=i, llm=llm)


def first_obs(r, t0):
    d0 = t0 + ((HOOK_PHASE - t0) % 7)
    pol = RecoveryPolicy(r.ctx.twin, t0, r.ctx.cfg.W, r.log())
    out = r.world.run(pol)
    return d0, r.world.observe(out, d0, pol.snap[d0])


@pytest.fixture(scope="module")
def run_net1():
    r = runner(1, W=3, policy="high_risk")
    res = r.run(180)
    return r, res


# ------------------------------------------------------------------------------------------- 1-3 parallel agents
def test_specialists_execute_in_parallel():
    r = runner(1, W=1, specialist_timeout_s=10.0)
    r.inject = {n: dict(sleep=0.8) for n in r.ctx.cfg.specialists}
    t, obs = first_obs(r, 180)
    r.ctx.new_cycle(t, obs); r.ctx.state_held = []
    t0 = time.time()
    r.graph_a.invoke(dict(t=t, findings=[], path=[]), config={"recursion_limit": 60})
    wall = time.time() - t0
    f = [x for x in r.ctx.of_kind("SpecialistFinding", t) if x.round == 1]
    assert len(f) == 6
    assert max(x.started_at for x in f) < min(x.finished_at for x in f), "all six investigations must overlap in time"
    assert wall < 6 * 0.8, f"sequential execution would take >= 4.8 s, took {wall:.2f}"


def test_findings_collected(run_net1):
    r, res = run_net1
    ctx = r.ctx
    for t in [x["t"] for x in res["trace"]]:
        f1 = [x for x in ctx.of_kind("SpecialistFinding", t) if x.round == 1]
        assert sorted(x.specialist for x in f1) == sorted(ctx.cfg.specialists)
        s = [x for x in ctx.of_kind("EvidenceSummary", t) if x.round == 1][0]
        assert sorted(s.reported) == sorted(ctx.cfg.specialists) and s.failed == []
        assert set(s.nodes) == set(ctx.F.node_id) if t == res["trace"][-1]["t"] else True


def test_failed_and_late_specialists_are_recorded_not_silent():
    r = runner(1, W=1, specialist_timeout_s=0.5)
    r.inject = {"weather": dict(fail=True), "logistics": dict(sleep=2.0)}
    t, obs = first_obs(r, 180)
    r.ctx.new_cycle(t, obs); r.ctx.state_held = []
    r.graph_a.invoke(dict(t=t, findings=[], path=[]), config={"recursion_limit": 60})
    f = {x.specialist: x for x in r.ctx.of_kind("SpecialistFinding", t) if x.round == 1}
    assert f["weather"].status == "failed" and "injected failure" in f["weather"].error
    assert f["logistics"].status == "timeout"
    s = [x for x in r.ctx.of_kind("EvidenceSummary", t) if x.round == 1][0]
    assert set(s.failed) == {"weather", "logistics"}
    summ = r.ctx.of_kind("NetworkRiskSummary", t)[0]
    assert set(summ.failed_specialists) >= {"weather", "logistics"} and "unavailable" in summ.narrative
    assert r.ctx.of_kind("RiskEstimate", t), "forecasting still runs on the remaining evidence"


# ------------------------------------------------------------------------------------------- 4-5 evidence quality
class _Ctx:
    def __init__(self, t, tables, twin):
        self.t, self.tables, self.twin = t, tables, twin


def _synthetic_alerts(rows):
    base = dict(scenario_id="test-00001", family="external", entity_type="region", status="forecast", text="x", event_time=0,
                publication_time=0, ingestion_time=0, forecast_prob=np.nan, duplicate_of=np.nan, entity="", true_event_id=np.nan,
                true_is_false_alarm=False)
    return pd.DataFrame([dict(base, alert_id=k, **r) for k, r in enumerate(rows)])


def test_contradictory_evidence_detected_and_triggers_follow_up():
    tw = network_twin("test", 1); tb = tables(1)
    reg = tw["manufacturers"][0]["region"]; n = tw["manufacturers"][0]["node_id"]
    tb = dict(tb)
    tb["alerts_v2"] = _synthetic_alerts([
        dict(source="weather service", reported_category="storm_forecast", entity_text=reg, event_time=200, observation_time=190, forecast_prob=0.6),
        dict(source="weather service", reported_category="storm_forecast", entity_text=reg, event_time=200, observation_time=195, forecast_prob=0.2,
             status="cancelled")])
    tools = SpecialistTools(_Ctx(198, tb, tw), None, {})
    f = WeatherSpecialist().investigate(tools, [n], 180)[n]
    assert any("cancelled" in c for c in f["contradictions"]) and any("revised down" in c for c in f["contradictions"])
    from mapsc.agents_v2.messages import SpecialistFinding, MessageMeta
    meta = MessageMeta(msg_id="x", run_id="r", cycle=198, producer="weather", available_at=198)
    sf = SpecialistFinding(meta=meta, specialist="weather", nodes={n: dict(f, flag="elevated")})
    out, failed, follow = aggregate([sf], [n], 1, V7RConfig())
    assert out[n]["follow_up"] and follow and follow[0]["specialist"] == "weather"
    out2, _, follow2 = aggregate([sf], [n], 2, V7RConfig())               # bounded: no follow-up after the last round
    assert not follow2


def test_stale_and_missing_evidence_flagged():
    tw = network_twin("test", 1); tb = dict(tables(1))
    n = tw["manufacturers"][0]["node_id"]
    from mapsc.agents_v2.specialists import FinancialSpecialist
    F = pd.DataFrame([dict(node_id=n, **{"credit_risk_score__z": 3.0, "credit_risk_score__last": 0.9, "credit_risk_score__age": 60.0,
                                         "credit_risk_score__n90": 2.0, "payment_terms_stress_days__n90": 0.0})])
    f = FinancialSpecialist().investigate(SpecialistTools(_Ctx(300, tb, tw), F, {}), [n], 180)[n]
    assert f["stale"] and f["staleness_days"] >= 60 and "payment_terms_stress_days" in f["missing"]
    assert any(e["name"] == "credit_risk_score" and e["observation_time"] == 240 for e in f["evidence"])


# ------------------------------------------------------------------------------------------- 6-8 provenance / as-of
def test_timestamps_and_provenance(run_net1):
    r, res = run_net1
    for m in r.ctx.messages.values():
        assert m.meta.available_at <= m.meta.cycle
        if m.kind == "SpecialistFinding" and m.status == "ok":
            for d in m.nodes.values():
                for e in d["evidence"]:
                    assert e.get("observation_time") is None or e["observation_time"] <= m.meta.cycle
        if m.kind == "RiskReport":
            assert any(r.ctx.get(x) is not None and r.ctx.get(x).kind == "RiskEstimate" for x in m.meta.evidence)


def test_future_information_does_not_change_predictions():
    tb = tables(1)
    r1 = runner(1, W=1, policy="none", tb=tb)
    t, obs = first_obs(r1, 180)
    fut = dict(tb)
    a = tb["alerts_v2"].copy(); s = tb["signals"].copy()
    fa = a[a.observation_time > t].copy(); fa["status"] = "active"; fa["reported_category"] = "warning_letter"; fa["source"] = "FDA warning letter"
    fut["alerts_v2"] = pd.concat([a[a.observation_time <= t], fa]); fs = s[s.observation_time > t].copy(); fs["value"] = 999.0
    fut["signals"] = pd.concat([s[s.observation_time <= t], fs])
    r2 = runner(1, W=1, policy="none", tb=fut)
    outs = []
    for r in (r1, r2):
        r.ctx.new_cycle(t, obs); r.ctx.state_held = []
        r.graph_a.invoke(dict(t=t, findings=[], path=[]), config={"recursion_limit": 60})
        est = r.ctx.of_kind("RiskEstimate", t)[0]
        fin = {f.specialist: f.nodes for f in r.ctx.of_kind("SpecialistFinding", t) if f.round == 1}
        outs.append((est.probs, {k: {n: (d["flag"], len(d["evidence"])) for n, d in v.items()} for k, v in fin.items()}))
    assert outs[0] == outs[1]


def test_probabilities_come_from_validated_model(run_net1):
    r, res = run_net1
    ctx = r.ctx
    t = res["trace"][-1]["t"]
    est = ctx.of_kind("RiskEstimate", t)[0]
    pr = ctx.fc.predict_features(ctx.F[[c for c in ctx.F.columns if not c.startswith(("bb_", "pp_", "sis_", "reg_peers"))]])
    for row in pr.itertuples():
        assert est.phase3[row.node_id][int(row.horizon)] == pytest.approx(row.p_cal_monotone, abs=1e-12)
    assert set(est.source.values()) == {"phase3"}, "final runtime: Phase 3 is the only probability source"
    assert ctx.experts is None and ctx.fusion is None
    for H in est.source:
        for n in est.probs:
            assert est.probs[n][H] == est.phase3[n][H]
            lo, hi = est.interval[n][H]
            assert lo <= hi                                              # interval belongs to the same (Phase 3) model
    for rep in ctx.of_kind("RiskReport", t):
        assert rep.probs == {int(k): v for k, v in est.probs[rep.node].items()}


def test_llm_cannot_fabricate_or_alter_probabilities():
    bad = LLMClient(provider="mock", model="liar", mock_fn=lambda a, p, pr: "Model probability is 95% for all suppliers within 3 days.")
    r = runner(1, W=1, policy="none", llm=bad)
    t, obs = first_obs(r, 180)
    r.ctx.new_cycle(t, obs); r.ctx.state_held = []
    r.graph_a.invoke(dict(t=t, findings=[], path=[]), config={"recursion_limit": 60})
    est = r.ctx.of_kind("RiskEstimate", t)[0]
    reps = r.ctx.of_kind("RiskReport", t)
    assert reps
    for rep in reps:
        assert rep.narrative_source == "llm_rejected_fallback" and "95%" not in rep.narrative
        assert rep.probs == {int(k): v for k, v in est.probs[rep.node].items()}
    facts = dict(probs={"30": 0.123}, interval={"30": [0.1, 0.15]})
    assert validate_narrative("The model probability at 30 days is 12.3%.", facts)[0]
    assert not validate_narrative("The model probability at 30 days is 40%.", facts)[0]


def test_reports_and_network_summary(run_net1):
    r, res = run_net1
    ctx = r.ctx
    t = res["trace"][-1]["t"]
    est = ctx.of_kind("RiskEstimate", t)[0]
    reps = ctx.of_kind("RiskReport", t); s = ctx.of_kind("NetworkRiskSummary", t)[0]
    assert sum(s.levels.values()) == len(est.probs) == s.n_nodes
    for rep in reps:
        assert set(rep.probs) == {7, 14, 30, 60} and set(rep.interval) == {7, 14, 30, 60}
        assert rep.evidence_reliability in ("high", "medium", "low", "none")
        assert "Model probability" in rep.narrative and rep.affected is not None
    high = [n for n, p in est.probs.items() if p[30] >= ctx.cfg.report_min_p30]
    assert set(high) <= {x.node for x in reps}


# ------------------------------------------------------------------------------------------- 9 preparedness ledger
def test_recommendations_accepted_completed_tracked_separately(run_net1):
    r, res = run_net1
    led = r.prep.ledger
    c = led.counts()
    assert c["recommended"] >= c["accepted"] + c["rejected"] - 0 and c["accepted"] >= c["completed"] + c["failed"] - c["expired"]
    done = {rid for (_, s, rid, ch) in led.history if s == "completed"}
    for e in r.prep.gateway.log:                                         # every network change has a COMPLETED, executable rec
        assert e["rec_id"] in done and led.recs[e["rec_id"]].executable
    for rid, rec in led.recs.items():
        if led.status[rid] in ("recommended", "accepted", "rejected", "failed"):
            assert all(e["rec_id"] != rid for e in r.prep.gateway.log), "no state change without completion"
    kinds = {u.status for u in r.ctx.of_kind("RecommendationUpdate")}
    assert {"accepted", "completed"} <= kinds


def test_policy_none_changes_nothing_and_is_reproducible():
    a = runner(1, W=2, policy="none"); ra = a.run(180)
    assert ra["ledger"]["accepted"] == 0 and a.prep.gateway.log == []
    b1 = runner(1, W=2, policy="all"); rb1 = b1.run(180)
    b2 = runner(1, W=2, policy="all"); rb2 = b2.run(180)
    assert rb1["ledger"] == rb2["ledger"] and [(e["rec_id"], e["day"]) for e in b1.prep.gateway.log] == [(e["rec_id"], e["day"]) for e in b2.prep.gateway.log]
    assert np.allclose(rb1["out"]["product"]["unmet"], rb2["out"]["product"]["unmet"])


# ------------------------------------------------------------------------------------------- 10-12 workflow separation
class _HighRisk:
    """Forecaster stub: every node at 99 % - a prediction must never start recovery."""

    def __init__(self, fc):
        self.fc, self.version = fc, "stub-high"

    def predict_features(self, F):
        pr = self.fc.predict_features(F)
        pr["p_cal_monotone"] = 0.99; pr["p_cal"] = 0.99
        return pr


def test_predicted_risk_cannot_activate_recovery():
    tb = dict(tables(1))
    a = tb["alerts_v2"]; tb["alerts_v2"] = a[a.family != "event_report"]
    r = runner(1, W=2, policy="all", tb=tb, fc=_HighRisk(G()["fc"]))
    nodes_a = set(r.graph_a.get_graph().nodes)
    assert not nodes_a & {"recovery_plan", "plan", "compliance", "safety", "execute"}, "Workflow A has no planning / execution node"
    res = r.run(180)                                                     # no inactive line in this window for network 1
    for x in res["trace"]:
        assert x["path_b"] == ["confirm"]
    assert not [e for e in r.ctx.gateway.log if e["kind"] == "recovery"]
    assert all(m.basis != "observed_line_stop" for m in r.ctx.of_kind("ConfirmedDisruption"))


def test_only_reliable_observable_evidence_confirms():
    tw = network_twin("test", 1); tb = dict(tables(1)); n = tw["manufacturers"][0]["node_id"]
    site_txt = f"site {n.split('-')[1]}-{n.split('-')[2]}"

    def confirmed(rows, t=300):
        tb["alerts_v2"] = _synthetic_alerts([dict(r, family="event_report", entity_type="supplier", entity_text=site_txt, status="active",
                                                  reported_category="quality_failure") for r in rows])
        ctx = _Ctx(t, tb, tw); ctx.obs = dict(snapshot=dict(active=np.ones(len(tw["links"]), bool)))
        msgs = []
        ctx.meta = lambda *a, **k: __import__("mapsc.agents_v2.messages", fromlist=["MessageMeta"]).MessageMeta(
            msg_id=f"m{len(msgs)}", run_id="r", cycle=t, producer="confirmation", available_at=k.get("available_at", t))
        ctx.put = lambda m: msgs.append(m)
        ctx.get = lambda i: None
        return [m.basis for m in ConfirmationAgent(ctx).run()]
    assert confirmed([dict(source="unverified report", observation_time=290)]) == []
    assert confirmed([dict(source="news", observation_time=290)]) == []
    assert confirmed([dict(source="news", observation_time=290), dict(source="trade press", observation_time=295)]) == ["corroborated_reports"]
    assert confirmed([dict(source="FDA enforcement report", observation_time=290)]) == ["authoritative_report"]
    assert confirmed([dict(source="FDA enforcement report", observation_time=310)]) == [], "future report invisible"


def test_confirmation_ignores_hidden_columns():
    tw = network_twin("test", 1); tb = dict(tables(1))
    tb2 = dict(tb); a = tb["alerts_v2"].copy()
    a["entity"] = "MFR-XX-99"; a["true_event_id"] = -1; a["true_is_false_alarm"] = True   # poison hidden truth
    tb2["alerts_v2"] = a
    outs = []
    for t_ in (tb, tb2):
        r = runner(1, W=1, policy="none", tb=t_)
        t, obs = first_obs(r, 180)
        r.ctx.new_cycle(t, obs)
        outs.append(sorted((m.node, m.basis, tuple(m.alert_ids)) for m in r.confirmation.run()))
    assert outs[0] == outs[1] and outs[0]


# ------------------------------------------------------------------------------------------- 13-14 recovery state
def test_recovery_uses_latest_observed_state(run_net1):
    r, res = run_net1
    plans = r.ctx.of_kind("RecoveryPlanProposal")
    assert plans, "network 1 has a confirmed disruption in this window"
    for p in plans:
        assert p.decision_day == p.meta.cycle and set(p.confirmed) <= {m.node for m in r.ctx.of_kind("ConfirmedDisruption")}
    # the plan's initial inventory is the inventory observed in the hook snapshot of that day
    t = plans[-1].decision_day
    pol = RecoveryPolicy(r.ctx.twin, 180, r.ctx.cfg.W, [e for e in res["log"] if e["day"] < t])
    out = r.world.run(pol); obs = r.world.observe(out, t, pol.snap[t])
    st = build_state(obs, r.ctx.tables, r.ctx.twin)
    st.events = [e for e in st.events if e["node"] in set(plans[-1].confirmed)]   # recovery uses confirmed events only
    assert st.digest() == plans[-1].state_digest


def test_confirmed_preparedness_enters_physical_state():
    # network 4, product 2: its supplier has spare capacity (on network 1 product 0 the supplier is capacity-bound and
    # extra orders only lengthen its backlog - the physics, not the policy, decides what arrives)
    i, t0 = 4, 180
    twin = network_twin("test", i); world = World("test", i)
    d0 = t0 + ((HOOK_PHASE - t0) % 7)
    base = world.run(RecoveryPolicy(twin, t0, 26, []))
    prep = [dict(kind="preparedness", day=d0, until=d0 + 56, rec_id="R1", m={2: 2.0})]
    pol = RecoveryPolicy(twin, t0, 26, prep); out = world.run(pol)
    assert pol.act[d0]["stock_mult"][2] >= 2.0 and pol.act[d0 + 56]["stock_mult"][2] == pytest.approx(1.0)
    inv = lambda o: o["product"]["inventory"][2, d0 + 14:d0 + 56].mean()
    assert inv(out) > inv(base), "a confirmed extra-inventory action raises physical inventory (through ordering + lead time)"
    acc_only = RecoveryPolicy(twin, t0, 26, [])                          # accepted but not completed -> no log entry -> no change
    assert np.allclose(world.run(acc_only)["product"]["inventory"], base["product"]["inventory"])


# ------------------------------------------------------------------------------------------- 15 safety / compliance
def test_recovery_execution_cannot_bypass_safety(run_net1):
    r, _ = run_net1
    r2 = runner(1, W=1, policy="none")
    def tamper(p):
        s = list(p.sigma); s[0] = 1.0 - s[0]
        return p.model_copy(update=dict(sigma=s))
    r2.tamper = tamper
    res = r2.run(180)
    assert not [e for e in r2.ctx.gateway.log if e["kind"] == "recovery"]
    sr = r2.ctx.of_kind("SafetyResult")
    assert sr and not sr[0].approved and not sr[0].checks["plan_hash"]
    ctx = r.ctx                                                          # forged / reused / stale authorisations
    p = ctx.of_kind("RecoveryPlanProposal")[-1]
    auth = [a for a in ctx.of_kind("ExecutionAuthorisation") if a.plan_hash == p.plan_hash][0]
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(auth.model_copy(update=dict(token="0" * 64)), p, ctx.pending_pdata)
    with pytest.raises(UnauthorisedExecution):
        ctx.gateway.commit(auth, p, ctx.pending_pdata)                   # already used / stale cycle


def test_recovery_compliance_rejects_share_increase_at_held_site(run_net1):
    r, _ = run_net1
    ctx = r.ctx
    p = ctx.of_kind("RecoveryPlanProposal")[-1]
    pdx = ctx.pending_pdata
    L = pdx.links; nL = len(L)
    held = [l for l in range(nL) if L.held.iat[l] and not L.down.iat[l] and L.share0.iat[l] < 0.9]
    if not held:
        pytest.skip("no held link in this state")
    l = held[0]
    sig = np.asarray(p.sigma, float).reshape(-1, nL).copy(); sig[:, l] = min(1.0, L.share0.iat[l] + 0.3)
    from mapsc.agents_v2.recovery_agent import RecoveryAgent
    q = p.model_copy(update=dict(sigma=[float(x) for x in sig.reshape(-1)]))
    ctx.t = p.decision_day
    res = r.compliance.check(RecoveryAgent.compliance_view(q, nL), pdx)
    assert not res.approved and any(v["rule"] == "R2_regulatory_hold" for v in res.violations)


# ------------------------------------------------------------------------------------------- 16 plan vs execution
def _controlled(i, t0, t, W=8):
    tb = tables(i); twin = network_twin("test", i); world = World("test", i)
    kcap = D.build(twin, t0, ({}, {}, {}, {})).links.Kcap.to_numpy()
    pol = LogPolicy(twin, t0, 26, [], kcap); out = world.run(pol); nP = len(twin["products"])
    obs = world.observe(out, t, pol.snap[t]); st = build_state(obs, tb, twin)
    pdx = RO.make_pdata(st, twin, None, W=W); dg = diagnose(st, pdx.links, twin, G()["dur"])
    true_dem = out["product"]["demand"][:, t:t + 7 * W].reshape(nP, W, 7).sum(2)
    true_ev = [e for e in world.sc["events"] if e.get("category") == "supply"]
    rp = RL.plan(pdx, twin, st, [true_ev], [1.0], dg["inactive_links"], w_na=1, demand=true_dem)
    from mapsc.agents_v2.recovery_exec import schedule
    sh, m = schedule(rp, (pdx.links["product"].to_numpy(), pdx.links.share0.to_numpy()))
    out2 = world.run(RecoveryPolicy(twin, t0, 26, [dict(kind="recovery", day=t, shares=sh, m=m)]))
    planned = rp.expected("unmet").sum(); executed = out2["product"]["unmet"][:, t:t + 7 * W].sum()
    return planned, executed, true_dem.sum()


@pytest.mark.parametrize("case", [(1, 450, 611), (4, 450, 450)])
def test_recovery_plan_consistent_with_physical_execution_controlled(case):
    """Controlled condition (planner given the true events and demand): the recovery LP's planned unmet demand over 8
    weeks must agree with what the unchanged simulator executes within 25 % of the larger value (pre-set tolerance)."""
    planned, executed, dem = _controlled(*case)
    assert abs(planned - executed) <= 0.25 * max(planned, executed, 1.0), (planned, executed)


# ------------------------------------------------------------------------------------------- preservation
def test_phase1_to_7_code_unchanged():
    r = subprocess.run(["git", "diff", "--stat", "v2-phase7", "--", "mapsc/sim", "mapsc/sim2", "mapsc/forecast", "mapsc/prescribe",
                        "mapsc/closedloop", "mapsc/agents_v2/graph.py", "mapsc/agents_v2/runner.py", "mapsc/agents_v2/coordinator.py",
                        "mapsc/agents_v2/planning_agent.py", "mapsc/agents_v2/compliance_agent.py", "mapsc/agents_v2/safety_agent.py",
                        "mapsc/agents_v2/tools.py", "mapsc/agents_v2/state.py"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("git history not available")
    assert r.stdout.strip() == "", r.stdout
