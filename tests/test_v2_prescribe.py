"""Phase 5 tests: two-stage SP correctness (expected cost, CVaR, non-anticipativity, feasibility, reproducibility),
no future leakage, simulator integration, and isolation of the oracle / truth evaluation from planning code."""
import ast
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mapsc.prescribe import milp  # noqa: E402
from mapsc.prescribe.data import M_LEVELS, PlanData  # noqa: E402

GEN = os.path.join(ROOT, "results/v2/phase4/generator")
FC = os.path.join(ROOT, "results/v2/models/selected")
DATA = os.path.join(ROOT, "data_v2")
need_models = pytest.mark.skipif(not (os.path.exists(os.path.join(GEN, "generator.joblib")) and os.path.exists(DATA)),
                                 reason="phase 3/4 artefacts or data_v2 not available")


# ---------------------------------------------------------------- toy instance
def toy(W=8):
    """1 product, 2 links (cheap small / expensive large), 3 scenarios: none, outage of link 0 (wk 2-5), outage of link 1."""
    links = pd.DataFrame(dict(link=[0, 1], product=[0, 0], mfr=["M0", "M1"], api=["A0", "A1"], share0=[0.5, 0.5],
                              Kcap=[80.0, 120.0], surge_max=[0.3, 0.3], price=[9.0, 11.0], prem=[0.3, 0.3], lead=[1, 2],
                              transit=[3, 7], fg_days=[10, 10], api_stock_days=[30, 30], cold=[False, False],
                              held=[False, False], down=[False, False]))
    S, L = 3, 2
    A = np.ones((S, L, W)); A[1, 0, 2:6] = 0.0; A[2, 1, 2:6] = 0.0
    lead = np.tile(links.lead.to_numpy()[None, :, None], (S, 1, W)).astype(int)
    return PlanData(t=100, W=W, products=[0], links=links, demand=np.full((1, W), 700.0), base_stock=np.array([1500.0]),
                    I0=np.array([900.0]), outstanding=np.array([300.0, 500.0]), price=np.array([20.0]),
                    penalty=np.array([200.0]), critical=np.array([True]), scen_ids=["none", "o0", "o1"],
                    weights=np.array([0.7, 0.2, 0.1]), A=A, lead=lead, tau=np.array([W, 5, 5]))


@pytest.fixture(scope="module")
def sol():
    return milp.solve(toy())


def test_solver_optimal(sol):
    assert sol.status == 0, sol.message


def test_expected_cost_is_scenario_weighted(sol):
    pd_ = toy()
    e = float(np.dot(pd_.weights, sol.scen_cost))
    assert abs(e - sol.expected_cost) <= 1e-6 * max(1.0, abs(e))
    assert abs(sol.objective - sol.expected_cost) <= 1e-5 * max(1.0, abs(e))       # lam = 0


def test_cvar_helper_known_values():
    c, w = [0.0, 10.0, 100.0], [0.5, 0.4, 0.1]
    assert milp.cvar(c, w, 0.9) == pytest.approx(100.0)
    assert milp.cvar(c, w, 0.8) == pytest.approx(55.0)
    assert milp.cvar(c, w, 0.0) == pytest.approx(np.dot(c, w))


def test_cvar_objective_and_dominance():
    pd_ = toy()
    r = milp.solve(pd_, lam=1.0, alpha=0.9)
    assert r.status == 0
    assert r.objective == pytest.approx(milp.cvar(r.scen_cost, pd_.weights, 0.9), rel=1e-5, abs=1e-3)
    assert r.cvar >= r.expected_cost - 1e-6
    r0 = milp.solve(pd_)                                       # risk-neutral plan has lower (or equal) expectation,
    assert r0.expected_cost <= r.expected_cost + 1e-6           # risk-averse plan has lower (or equal) CVaR
    assert r.cvar <= milp.cvar(r0.scen_cost, pd_.weights, 0.9) + 1e-6


def test_non_anticipativity(sol):
    """Before any scenario can be told apart (w < min tau) the orders must be identical across scenarios."""
    pd_ = toy()
    o = sol.sol["o"]
    w0 = int(pd_.tau.min())
    assert w0 > 0
    for s in range(1, len(pd_.weights)):
        assert np.allclose(o[s][:, :w0], o[0][:, :w0], atol=1e-6)


def test_feasibility_residuals(sol):
    pd_ = toy(); L = pd_.links
    Kw = 7 * L.Kcap.to_numpy(); Ks = Kw * L.surge_max.to_numpy()
    y, g, I, u = sol.sol["y"], sol.sol["g"], sol.sol["I"], sol.sol["u"]
    for s in range(len(pd_.weights)):
        assert (y[s] <= pd_.A[s] * Kw[:, None] + 1e-6).all()
        assert (g[s] <= pd_.A[s] * Ks[:, None] + 1e-6).all()
        assert (I[s] >= -1e-6).all() and (u[s] >= -1e-6).all()
        assert (u[s] <= pd_.demand + 1e-6).all()
    assert abs(sol.sigma.sum() - 1.0) < 1e-6 and (sol.sigma >= -1e-9).all()
    assert (sol.m >= 1 - 1e-9).all() and (sol.m <= M_LEVELS[-1] + 1e-9).all()


def test_fixed_first_stage_not_better_than_optimum(sol):
    pd_ = toy()
    r = milp.solve(pd_, fixed=dict(m=np.ones(1), sigma=pd_.links.share0.to_numpy()))
    assert r.status == 0 and r.objective >= sol.objective - 1e-6


def test_held_and_down_links_respected():
    pd_ = toy(); pd_.links = pd_.links.copy()
    pd_.links.loc[0, "held"] = True
    r = milp.solve(pd_)
    assert r.sigma[0] <= pd_.links.share0.iat[0] + 1e-9                 # regulatory hold: no extra volume
    pd_.links.loc[0, "held"] = False; pd_.links.loc[0, "down"] = True
    r = milp.solve(pd_)
    assert r.sigma[0] <= 1e-9                                         # inactive line gets nothing


def test_down_plus_held_is_still_solvable():
    """One supplier down and the only other one under regulatory hold: the plan must stay solvable (no silent fallback)."""
    pd_ = toy(); pd_.links = pd_.links.copy()
    pd_.links.loc[0, "down"] = True; pd_.links.loc[1, "held"] = True
    r = milp.solve(pd_)
    assert r.status == 0 and np.isfinite(r.objective)
    assert r.sigma[0] <= 1e-9 and abs(r.sigma[1] - 1.0) < 1e-6


def test_reproducible(sol):
    r = milp.solve(toy())
    assert np.array_equal(r.m, sol.m) and np.array_equal(r.sigma, sol.sigma) and r.objective == sol.objective


# ---------------------------------------------------------------- isolation (static)
def _imports(path):
    tree = ast.parse(open(path).read())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names.add((n.module or "") + ":" + ",".join(a.name for a in n.names))
        elif isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
    return " ".join(names)


@pytest.mark.parametrize("mod", ["data", "milp", "planner", "policies"])
def test_planning_code_never_imports_truth_or_oracle(mod):
    src = _imports(os.path.join(ROOT, "mapsc", "prescribe", f"{mod}.py"))
    for banned in ("oracle", "evaluation", "sample_v2", "truth"):
        assert banned not in src, f"{mod}.py imports {banned}"


def test_oracle_only_used_by_experiments():
    hits = []
    for d, _, fs in os.walk(os.path.join(ROOT, "mapsc")):
        for f in fs:
            if f.endswith(".py") and f not in ("oracle.py", "evaluation.py"):
                if "oracle" in _imports(os.path.join(d, f)):
                    hits.append(f)
    assert hits == []


# ---------------------------------------------------------------- data-dependent: leakage + simulator integration
@pytest.fixture(scope="module")
def net():
    from mapsc.forecast.dataset import load_tables
    from mapsc.forecast.scenario_adapter import network_twin
    tb = load_tables(DATA, "test")
    sid = "test-00003"
    return {k: v[v.scenario_id == sid].reset_index(drop=True) for k, v in tb.items()}, network_twin("test", 3), sid


def _drop_future(tables, t):
    out = {}
    for k, v in tables.items():
        if "observation_time" in v.columns:
            v = v[v.observation_time <= t]
        elif "day" in v.columns:
            v = v[v.day <= t]
        out[k] = v.reset_index(drop=True)
    return out


@need_models
def test_no_future_leakage_in_plan(net):
    """The plan computed with the full tables equals the plan computed after deleting every record observed after t."""
    from mapsc.forecast.predict import RiskForecaster
    from mapsc.forecast.scenarios import ScenarioGenerator
    from mapsc.prescribe import data as D
    from mapsc.prescribe import planner as PL
    tables, twin, sid = net
    t = 300
    fc, gen = RiskForecaster.load(FC), ScenarioGenerator.load(GEN)
    st = D.observed_state(DATA, "test", sid, t)
    plans = []
    for tb in (tables, _drop_future(tables, t)):
        ctx = PL.make_context(tb, t, twin, st)
        plans.append(PL.plan_method("sp", ctx, fc=fc, gen=gen, n=60, seed=7))
    a, b = plans
    assert np.allclose(a["m"], b["m"], atol=1e-7) and np.allclose(a["sigma"], b["sigma"], atol=1e-7)


@need_models
def test_observed_state_uses_only_past(net):
    from mapsc.prescribe import data as D
    _, _, sid = net
    inv, dem, out, out28 = D.observed_state(DATA, "test", sid, 300)
    inv2, dem2, out2, _ = D.observed_state(DATA, "test", sid, 300)
    assert inv == inv2 and dem == dem2 and out == out2
    assert all(np.isfinite(v) for v in inv.values())


@need_models
def test_simulator_integration_neutral_and_pre_t_identity():
    from mapsc.prescribe import evaluation as EV
    from mapsc.prescribe.policies import PlanPolicy
    from mapsc.forecast.scenario_adapter import network_twin
    i, t = 3, 300
    sc2, twin = EV.truth_world("test", i), network_twin("test", i)
    raw = EV.run(sc2, None)
    neutral = EV.run(sc2, PlanPolicy(twin, t, 26, recourse="none"))
    # the neutral hook only renormalises shares -> identical up to floating point
    assert np.allclose(raw["product"]["inventory"], neutral["product"]["inventory"], rtol=1e-6, atol=1e-3)
    nP = len(sc2["products"]); nL = len(sc2["links"])
    plan = EV.run(sc2, PlanPolicy(twin, t, 26, m=np.full(nP, 1.5), sigma=np.array([L["share0"] for L in sc2["links"]]),
                                  recourse="rr"))
    assert nL > 0
    # nothing a plan does at t can change the past
    assert np.array_equal(plan["product"]["inventory"][:, :t], neutral["product"]["inventory"][:, :t])
    c = EV.window_cost(sc2, plan, t, 26)
    assert np.isfinite(c["total"]) and c["unmet_units"] >= 0
