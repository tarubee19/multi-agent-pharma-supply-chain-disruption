"""Phase 6 tests (brief §13): leakage, state carry-forward, diagnosis, scenario refresh, re-optimisation constraints,
physical conservation, non-anticipativity, oracle isolation, reproducibility, threshold selection, preservation."""
import ast
import copy
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

GEN = os.path.join(ROOT, "results/v2/phase4/generator")
FC = os.path.join(ROOT, "results/v2/models/selected")
DATA = os.path.join(ROOT, "data_v2")
need = pytest.mark.skipif(not (os.path.exists(os.path.join(GEN, "generator.joblib")) and os.path.exists(DATA)),
                          reason="phase 3/4 artefacts or data_v2 not available")
I_NET, T0, W_SHORT = 31, 180, 8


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
    return dict(tb=tb, twin=twin, world=World("test", I_NET), fc=RiskForecaster.load(FC), gen=ScenarioGenerator.load(GEN),
                dur=DurationModel(pd.read_parquet(os.path.join(DATA, "train/events.parquet"))),
                kcap=D.build(twin, T0, ({}, {}, {}, {})).links.Kcap.to_numpy())


@pytest.fixture(scope="module")
def cl(env):
    from mapsc.closedloop.engine import ClosedLoopConfig, run_closed_loop
    cfg = ClosedLoopConfig(W=W_SHORT, interval=2, seed=7)
    return run_closed_loop(env["world"], env["twin"], env["tb"], env["fc"], env["gen"], env["dur"], cfg, T0, env["kcap"])


def _drop_future(tables, t):
    out = {}
    for k, v in tables.items():
        if "observation_time" in v.columns:
            v = v[v.observation_time <= t]
        out[k] = v.reset_index(drop=True)
    return out


def _state(env, d, tables=None, log=()):
    from mapsc.closedloop.execution import LogPolicy
    from mapsc.closedloop.state import build_state
    pol = LogPolicy(env["twin"], T0, 26, list(log), env["kcap"])
    out = env["world"].run(pol)
    return build_state(env["world"].observe(out, d, pol.snap[d]), tables if tables is not None else env["tb"], env["twin"]), out, pol


# ------------------------------------------------------------------------------------------------ 1. state leakage
@need
def test_state_has_no_future_and_is_deterministic(env):
    d = 184
    s1, out, _ = _state(env, d)
    s2, _, _ = _state(env, d, tables=_drop_future(env["tb"], d))
    assert s1.digest() == s2.digest()                                  # future records cannot change the snapshot
    for k, v in s1.hist.items():
        assert v.shape[1] == d                                         # only days < t
    s3, _, _ = _state(env, d)
    assert s3.digest() == s1.digest()                                  # same information -> same snapshot


# ------------------------------------------------------------------------------------------------ 2. diagnosis leakage
@need
def test_diagnosis_has_no_future_duration(env):
    from mapsc.closedloop.diagnosis import diagnose
    from mapsc.closedloop import reopt as RO
    d = 212
    s, _, _ = _state(env, d)
    pdx = RO.make_pdata(s, env["twin"], None)
    a = diagnose(s, pdx.links, env["twin"], env["dur"], mode="prior")
    tb2 = dict(env["tb"]); tb2.pop("events", None)                     # hidden truth tables removed entirely
    tb2["alerts_v2"] = tb2["alerts_v2"].assign(true_event_id=-1, true_is_false_alarm=False)
    s2, _, _ = _state(env, d, tables=tb2)
    b = diagnose(s2, pdx.links, env["twin"], env["dur"], mode="prior")
    assert [(e["node"], e["residual_q"], e["est_loss"]) for e in a["events"]] == [(e["node"], e["residual_q"], e["est_loss"]) for e in b["events"]]
    src = open(os.path.join(ROOT, "mapsc/closedloop/diagnosis.py")).read()
    for banned in ("end_day", "recovery_day", "true_", "label_"):
        assert banned not in src.replace("ev.end_day", "")              # only the TRAINING duration model reads end_day
    # residual duration is a conditional quantile, never the realised end
    r = env["dur"].residual("regulatory_action", 30)
    assert len(r) == 3 and r[0] <= r[1] <= r[2]


# ------------------------------------------------------------------------------------------------ 3, 4, 7, 9 risk refresh
@need
def test_asof_risk_refresh_and_active_exclusion(env):
    from mapsc.closedloop import scenarios as SC
    t = 212
    a = SC.refresh_risk(env["tb"], t, env["twin"], env["fc"], env["gen"], ["MFR-IN-02"], n=60, seed=3)
    b = SC.refresh_risk(_drop_future(env["tb"], t), t, env["twin"], env["fc"], env["gen"], ["MFR-IN-02"], n=60, seed=3)
    Ra, Rb = a.node_risk.set_index("node_id"), b.node_risk.set_index("node_id")
    assert np.allclose(Ra.F_30, Rb.F_30.loc[Ra.index])                 # as-of features: future rows irrelevant
    assert Ra.loc["MFR-IN-02", "F_30"] == 0.0                           # disrupted node not ordinary at-risk
    assert not (a.events.node_id == "MFR-IN-02").any() if len(a.events) else True   # no double counting
    assert np.allclose(a.scenarios.weight.to_numpy(), b.scenarios.weight.to_numpy())


@need
def test_scenario_weights_valid_after_update(env):
    from mapsc.closedloop import reopt as RO
    from mapsc.closedloop import scenarios as SC
    from mapsc.closedloop.diagnosis import diagnose
    s, _, _ = _state(env, 212)
    pdx = RO.make_pdata(s, env["twin"], None)
    dg = diagnose(s, pdx.links, env["twin"], env["dur"], mode="prior")
    res = SC.refresh_risk(env["tb"], 212, env["twin"], env["fc"], env["gen"], dg["active_nodes"], n=60, seed=3)
    pd_, summ = SC.attach(pdx, env["twin"], res, dg, seed=3)
    assert abs(pd_.weights.sum() - 1) < 1e-9 and (pd_.weights >= 0).all()
    assert len(pd_.weights) == len(pd_.scen_ids) == pd_.A.shape[0]
    assert ((pd_.A >= -1e-12) & (pd_.A <= 1 + 1e-12)).all()
    if len(dg["branches"]) > 1:
        assert summ["n_branches"] == 3


# ------------------------------------------------------------------------------------------------ 5, 6 carry-forward
@need
def test_committed_decisions_and_state_carry_forward(env, cl):
    from mapsc.closedloop.execution import LogPolicy
    final = cl["out"]
    for e in cl["log"][1:]:
        prefix = [x for x in cl["log"] if x["day"] < e["day"]]
        out = env["world"].run(LogPolicy(env["twin"], T0, W_SHORT, prefix, env["kcap"]))
        d = e["day"]                                                   # later decisions never change the past
        assert np.array_equal(out["product"]["inventory"][:, :d], final["product"]["inventory"][:, :d])
        assert np.array_equal(out["link"]["outstanding"][:, :d], final["link"]["outstanding"][:, :d])
    for r in cl["recs"]:                                               # state = physical inventory actually present
        assert np.allclose(r["inventory"], np.round(np.maximum(cl["policy"].snap[r["t"]]["inventory"], 0), 1), atol=0.11)


@need
def test_reopt_starts_from_current_state(env, cl):
    from mapsc.closedloop import reopt as RO
    d = cl["log"][-1]["day"]
    s, out, pol = _state(env, d, log=[x for x in cl["log"] if x["day"] < d])
    pd_ = RO.make_pdata(s, env["twin"], None)
    assert np.allclose(pd_.I0, np.maximum(pol.snap[d]["inventory"], 0))
    assert np.allclose(pd_.outstanding, np.maximum(pol.snap[d]["outstanding"], 0))
    cur = np.asarray(pol.snap[d]["share"]); prod = pd_.links["product"].to_numpy()
    tot = np.bincount(prod, weights=cur); exp = cur / np.maximum(tot[prod], 1e-9)
    assert np.allclose(pd_.links.share0.to_numpy()[tot[prod] > 0], exp[tot[prod] > 0])


# ------------------------------------------------------------------------------------------------ 10, 11 constraints
@need
def test_reopt_respects_capacity_holds_and_inactive_lines(env):
    from mapsc.closedloop import reopt as RO
    from mapsc.closedloop import scenarios as SC
    from mapsc.closedloop.diagnosis import diagnose
    s, _, _ = _state(env, 212)
    s.known["held"] = sorted(set(s.known["held"]) | {"MFR-US-01"})
    act = s.known["active"].copy(); act[7] = False; s.known["active"] = act   # an inactive line (link 7, MFR-US-01)
    pdx = RO.make_pdata(s, env["twin"], None)
    dg = diagnose(s, pdx.links, env["twin"], env["dur"], mode="prior")
    res = SC.refresh_risk(env["tb"], 212, env["twin"], env["fc"], env["gen"], dg["active_nodes"], n=40, seed=3)
    pd_, _ = SC.attach(pdx, env["twin"], res, dg, seed=3)
    r = RO.solve(pd_)
    assert r.status == 0
    L = pd_.links
    Kw = 7 * L.Kcap.to_numpy(); Ks = Kw * L.surge_max.to_numpy()
    for k in range(len(pd_.weights)):
        assert (r.sol["y"][k] <= pd_.A[k] * Kw[:, None] + 1e-6).all() and (r.sol["g"][k] <= pd_.A[k] * Ks[:, None] + 1e-6).all()
    assert r.sigma[7] <= 1e-9 and pd_.A[:, 7].max() <= 1e-9                 # inactive line: no share, no capacity
    held = L.held.to_numpy()
    assert held[[5, 7]].all()
    assert r.sigma[5] <= L.share0.iat[5] + 1e-9


# ------------------------------------------------------------------------------------------------ 12 conservation
@need
def test_physical_inventory_conservation(env, cl):
    out = cl["out"]; sc = env["world"].sc
    lp = np.array([L["product"] for L in sc["links"]])
    R = np.zeros_like(out["product"]["inventory"]); np.add.at(R, lp, out["link"]["receipts"])
    I, d = out["product"]["inventory"], out["product"]["dispensed"]
    assert np.abs(I[:, 1:] - (I[:, :-1] + R[:, 1:] - d[:, 1:])).max() < 1e-3 * max(1.0, I.max())
    assert np.abs(out["product"]["demand"] - d - out["product"]["unmet"]).max() < 1e-6
    assert (I >= -1e-9).all()


# ------------------------------------------------------------------------------------------------ 13 non-anticipativity
@need
def test_first_decision_independent_of_future_truth(env):
    from mapsc.closedloop.engine import ClosedLoopConfig, run_closed_loop
    from mapsc.closedloop.world import World
    cfg = ClosedLoopConfig(W=1, seed=7)
    a = run_closed_loop(env["world"], env["twin"], env["tb"], env["fc"], env["gen"], env["dur"], cfg, T0, env["kcap"])
    w2 = World("test", I_NET, stress_t=184)                            # different future physics after day 184
    b = run_closed_loop(w2, env["twin"], env["tb"], env["fc"], env["gen"], env["dur"], cfg, T0, env["kcap"])
    assert a["recs"][0]["state_digest"] == b["recs"][0]["state_digest"]
    assert np.allclose(a["log"][0]["m"], b["log"][0]["m"]) and np.allclose(a["log"][0]["sigma"], b["log"][0]["sigma"])


# ------------------------------------------------------------------------------------------------ 14 isolation (static)
def _imports(path):
    tree = ast.parse(open(path).read())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names.add((n.module or "") + ":" + ",".join(a.name for a in n.names))
        elif isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
    return " ".join(names)


@pytest.mark.parametrize("mod", ["state", "diagnosis", "scenarios", "reopt", "gating", "execution", "engine"])
def test_planning_modules_never_import_truth(mod):
    src = _imports(os.path.join(ROOT, "mapsc", "closedloop", f"{mod}.py"))
    for banned in ("world", "oracle", "evaluation", "truth_world", "sample_v2", "labels"):
        assert banned not in src, f"{mod}.py imports {banned}"


def test_oracle_and_world_only_used_by_experiments():
    hits = []
    for d, _, fs in os.walk(os.path.join(ROOT, "mapsc")):
        for f in fs:
            if f.endswith(".py") and f not in ("oracle.py", "world.py", "evaluation.py"):
                s = _imports(os.path.join(d, f))
                if "closedloop.oracle" in s or "closedloop.world" in s or ".world:" in s or ("oracle" in s and "closedloop" in d):
                    hits.append(f)
    assert hits == []


# ------------------------------------------------------------------------------------------------ 15 reproducibility
@need
def test_closed_loop_reproducible(env, cl):
    from mapsc.closedloop.engine import ClosedLoopConfig, run_closed_loop
    cfg = ClosedLoopConfig(W=W_SHORT, interval=2, seed=7)
    b = run_closed_loop(env["world"], env["twin"], env["tb"], env["fc"], env["gen"], env["dur"], cfg, T0, env["kcap"])
    assert len(b["log"]) == len(cl["log"])
    for x, y in zip(cl["log"], b["log"]):
        assert x["day"] == y["day"] and np.array_equal(x["m"], y["m"]) and np.array_equal(x["sigma"], y["sigma"])
    assert np.array_equal(b["out"]["product"]["unmet"], cl["out"]["product"]["unmet"])


# ------------------------------------------------------------------------------------------------ gating
def test_gating_rules():
    from mapsc.closedloop import gating as GT
    from test_v2_prescribe import toy
    from mapsc.prescribe import milp
    pd_ = toy()
    sp = milp.solve(pd_)
    no = milp.solve(pd_, fixed=dict(m=np.ones(1), sigma=pd_.links.share0.to_numpy()))
    p_all, _ = GT.gate("always", pd_, sp); p_none, _ = GT.gate("never", pd_, sp)
    assert p_all.all() and not p_none.any()
    for kappa in (1e-6, 1.0, 1e9):                                     # prepare iff benefit > 0 and benefit >= kappa * cost
        g, det = GT.gate("conseq", pd_, sp, no, kappa=kappa)
        b, c = det["benefit"][0], det["prep_cost"][0]
        assert bool(g[0]) == bool(b > 0 and b >= kappa * max(c, 1e-9) - 0.1)
    pr, _ = GT.gate("prob", pd_, sp, risk={"M0": 0.3}, theta=0.2); pr2, _ = GT.gate("prob", pd_, sp, risk={"M0": 0.1}, theta=0.2)
    assert pr.all() and not pr2.any()
    m2, s2 = GT.combine(np.array([False]), pd_, sp.m, sp.sigma)
    assert np.allclose(m2, 1) and np.allclose(s2, pd_.links.share0)


# ------------------------------------------------------------------------------------------------ 16 thresholds from validation
def test_threshold_selection_uses_validation_only():
    import v2_p6_experiments as X
    rows = [dict(split="val", method=m, total=float(c)) for m, c in
            [("V_conseq_k1", 5), ("V_conseq_k2", 3), ("V_conseq_k4", 4), ("V_conseq_k8", 6), ("V_conseq_k16", 7),
             ("V_prob_th0.05", 9), ("V_prob_th0.1", 2), ("V_prob_th0.2", 8), ("V_prob_th0.4", 8)]]
    tmp = X.THR; X.THR = "/tmp/_thr_test.json"
    try:
        out = X.select([dict(ok=True, rows=rows)])
        assert out["kappa"] == 2.0 and out["theta"] == 0.10
        with pytest.raises(AssertionError):
            X.select([dict(ok=True, rows=rows + [dict(split="test", method="V_conseq_k1", total=0.0)])])
    finally:
        X.THR = tmp
    src = open(os.path.join(ROOT, "experiments/v2_p6_experiments.py")).read()
    assert '("val", i, t, SELECT' in src and "assert os.path.exists(THR)" in src
    if os.path.exists(os.path.join(ROOT, "results/v2/phase6/thresholds.json")):
        import json
        assert "validation" in json.load(open(os.path.join(ROOT, "results/v2/phase6/thresholds.json")))["source"]


# ------------------------------------------------------------------------------------------------ 17 preservation
def test_v1_and_phases_1_to_5_unchanged():
    paths = ["mapsc/sim", "mapsc/sim2", "mapsc/forecast", "mapsc/prescribe", "mapsc/piml.py", "mapsc/agents",
             "docs/v2/PHASE2.md", "docs/v2/PHASE3_DESIGN.md", "docs/v2/PHASE3_REPORT.md", "docs/v2/PHASE4_DESIGN.md",
             "docs/v2/PHASE4_REPORT.md", "docs/v2/PHASE5_DESIGN.md", "docs/v2/PHASE5_REPORT.md", "results/v2/phase5",
             "results/v2/phase4", "results/v2/models", "experiments/v2_p5_experiments.py", "tests/test_v2_prescribe.py"]
    try:
        r = subprocess.run(["git", "diff", "--stat", "v2-phase5", "--"] + paths, cwd=ROOT, capture_output=True, text=True, timeout=60)
    except Exception as e:                                                # pragma: no cover
        pytest.skip(f"git not available: {e}")
    if r.returncode != 0:
        pytest.skip("tag v2-phase5 not available")
    assert r.stdout.strip() == "", r.stdout
    r2 = subprocess.run(["git", "diff", "--stat", "v1-baseline", "--", "mapsc/sim", "mapsc/piml.py", "mapsc/agents"], cwd=ROOT,
                        capture_output=True, text=True, timeout=60)
    if r2.returncode == 0:
        assert r2.stdout.strip() == "", r2.stdout
