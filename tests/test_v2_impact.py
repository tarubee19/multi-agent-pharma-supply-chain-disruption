"""Phase 4 tests: impact dataset integrity, scenario validity, leakage, isolation of perfect information, reproducibility."""
import ast
import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.impact_dataset import APPLICABLE, TYPES, build_impact_table, check_impact_rows  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin, run, strip_twin, to_sim_events  # noqa: E402
from mapsc.forecast.scenarios import HS, ScenarioGenerator, transform  # noqa: E402
from mapsc.sim2.asof import is_hidden  # noqa: E402

GEN = os.path.join(ROOT, "results/v2/phase4/generator")
FC = os.path.join(ROOT, "results/v2/models/selected")
need = pytest.mark.skipif(not os.path.exists(os.path.join(GEN, "generator.joblib")), reason="phase 4 generator not built")


@pytest.fixture(scope="module")
def net():
    tb = load_tables(os.path.join(ROOT, "data_v2"), "test")
    sid = "test-00003"
    return {k: v[v.scenario_id == sid].reset_index(drop=True) for k, v in tb.items()}, network_twin("test", 3)


@pytest.fixture(scope="module")
def gen_fc():
    from mapsc.forecast.predict import RiskForecaster
    return ScenarioGenerator.load(GEN), RiskForecaster.load(FC)


# ---------------------------------------------------------------- dataset
def test_impact_dataset_integrity():
    rows, on, rep = build_impact_table(os.path.join(ROOT, "data_v2"), "val", cache_dir=os.path.join(ROOT, "cache/v2p4"))
    check_impact_rows(rows, on)                                     # t < onset, weights, applicability, bounds
    assert not on.duplicated(["scenario_id", "node_id", "onset_day"]).any()   # one primary event per onset (duplicates resolved)
    for tier, types in APPLICABLE.items():
        assert set(on[on.tier == tier].event_type) <= set(types)
    # no node has two onsets inside one active episode (Phase 1 overlap rule)
    assert (on.groupby(["scenario_id", "node_id"]).onset_day.diff().dropna() > 0).all()


def test_impact_split_contamination():
    s = {sp: set(pd.read_parquet(os.path.join(ROOT, f"cache/v2p4/{sp}.parquet"), columns=["scenario_id"]).scenario_id) for sp in ("train", "val", "test")}
    assert not (s["train"] & s["test"]) and not (s["train"] & s["val"]) and not (s["val"] & s["test"])


# ---------------------------------------------------------------- 1, 13: hidden fields / interface cannot access truth
def test_01_13_no_hidden_inputs(gen_fc):
    gen, _ = gen_fc
    assert not any(is_hidden(c) for c in gen.cols)
    for name in ("days_to_onset", "onset_day", "severity", "duration", "lead"):
        assert name not in gen.cols
    src = open(os.path.join(ROOT, "mapsc/forecast/scenarios.py")).read()
    tree = ast.parse(src)
    imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "PerfectInformation" not in imported and not any("impact_evaluate" in m for m in mods)
    assert "events.parquet" not in src and "node_health" not in src and "build_node_labels" not in src


# ---------------------------------------------------------------- 14: perfect information isolated
def test_14_perfect_information_is_evaluation_only():
    from mapsc.forecast import scenarios
    assert not hasattr(scenarios, "PerfectInformation") and not hasattr(scenarios, "oracle_occurrence_generator")
    out = subprocess.run(["grep", "-rl", "--include=*.py", "PerfectInformation\\|oracle_occurrence_generator", os.path.join(ROOT, "mapsc")], capture_output=True, text=True).stdout.split()
    assert all(p.endswith("impact_evaluate.py") for p in out)


# ---------------------------------------------------------------- 2: future observations cannot change earlier scenarios
@need
def test_02_future_records_do_not_change_scenarios(net, gen_fc):
    tb, twin = net; gen, fc = gen_fc
    t = 300
    a = gen.generate(tb, t, fc, twin=twin, n_scenarios=120, seed=5, simulate=False)
    t2 = {k: v.copy() for k, v in tb.items()}
    t2["signals"].loc[t2["signals"].observation_time > t, "value"] *= 50
    fut = t2["alerts_v2"].observation_time > t
    t2["alerts_v2"].loc[fut, "reported_category"] = "warning_letter"; t2["alerts_v2"].loc[fut, "forecast_prob"] = 0.99
    b = gen.generate(t2, t, fc, twin=twin, n_scenarios=120, seed=5, simulate=False)
    pd.testing.assert_frame_equal(a.events, b.events); pd.testing.assert_frame_equal(a.scenarios, b.scenarios)


# ---------------------------------------------------------------- 3, 5, 6, 7, 8, 9: validity
@need
@pytest.mark.parametrize("mode", ["nominal", "scale_1.5", "severe", "noisy", "historical"])
def test_03_05_06_07_08_09_scenario_validity(net, gen_fc, mode):
    tb, twin = net; gen, fc = gen_fc
    r = gen.generate(tb, 200, fc, twin=twin, n_scenarios=300, seed=1, probability_mode=mode, simulate=False)
    R = r.node_risk
    q = R[[f"q_{k}" for k in TYPES]].to_numpy()
    assert np.allclose(q.sum(1), 1) and (q >= 0).all()                                    # 3 type probabilities valid
    for tier, types in APPLICABLE.items():
        bad = [k for k in TYPES if k not in types]
        assert (R.loc[R.tier == tier, [f"q_{k}" for k in bad]].to_numpy() == 0).all()     # inapplicable types exactly 0
    assert abs(r.scenarios.weight.sum() - 1) < 1e-9 and (r.scenarios.weight >= 0).all()   # 5 weights
    assert r.scenarios.is_no_disruption.sum() == 1 and r.scenarios.weight[r.scenarios.is_no_disruption].iloc[0] > 0.2   # 6 meaningful no-disruption mass
    inc = R[["p_1_7", "p_8_14", "p_15_30", "p_31_60", "p_none_60"]].to_numpy()
    assert (inc >= -1e-12).all() and np.allclose(inc.sum(1), 1)                            # 7 coherent event-time probabilities
    F = R[[f"F_{H}" for H in HS]].to_numpy()
    assert (np.diff(F, axis=1) >= -1e-12).all() and (F >= 0).all() and (F <= 0.999).all()  # 8 horizon consistency after transform
    e = r.events
    assert not e.duplicated(["scenario_id", "node_id"]).any()                              # 9 one onset per node per scenario
    assert (e.groupby(["scenario_id", "root_id"]).event_type.nunique() == 1).all()          #   one root = one event type
    dis = e[e.event_type == "natural_disaster"]
    if len(dis):                                                                            #   a regional root shares one severity
        assert (dis.groupby(["scenario_id", "root_id"]).severity.nunique() == 1).all()


# ---------------------------------------------------------------- 4: physical bounds
@need
def test_04_physical_bounds(net, gen_fc):
    from mapsc.sim import pharmasim as ps
    tb, twin = net; gen, fc = gen_fc
    e = gen.generate(tb, 200, fc, twin=twin, n_scenarios=400, seed=2, probability_mode="scale_1.5", simulate=False).events
    assert e.severity.between(0, 1).all()
    for k, g in e[~e.permanent].groupby("event_type"):
        lo, hi = ps.EVENT_TYPES[k]["dur"]
        assert g.duration.between(lo - 1, hi + 1).all()
        if k == "logistics_disruption":
            assert g.severity.between(*ps.EVENT_TYPES[k]["loss"]).all()
    assert (e[e.permanent].event_type == "discontinuation").all()
    assert e[e.event_type == "discontinuation"].link_id.notna().all()                 # a discontinuation always names its product line
    assert e.onset_offset.between(1, 60).all()


# ---------------------------------------------------------------- 10, 15: reproducibility
@need
def test_10_15_reproducible(net, gen_fc):
    tb, twin = net; gen, fc = gen_fc
    a = gen.generate(tb, 250, fc, twin=twin, n_scenarios=200, seed=9, simulate=True)
    b = gen.generate(tb, 250, fc, twin=twin, n_scenarios=200, seed=9, simulate=True)
    pd.testing.assert_frame_equal(a.events, b.events); pd.testing.assert_frame_equal(a.scenarios, b.scenarios)
    c = gen.generate(tb, 250, fc, twin=twin, n_scenarios=200, seed=10, simulate=False)
    assert not a.events[["node_id", "onset_day"]].equals(c.events[["node_id", "onset_day"]])


# ---------------------------------------------------------------- 11: v1 simulator unchanged
def test_11_v1_simulator_unchanged():
    out = subprocess.run(["git", "-C", ROOT, "diff", "--stat", "v1-baseline", "--", "mapsc/sim"], capture_output=True, text=True).stdout
    assert out.strip() == ""


# ---------------------------------------------------------------- 12: adapter semantics
def test_12_adapter_semantics():
    twin = network_twin("test", 3)
    assert all(e["type"] == "planned_maintenance" for e in twin["events"])
    assert all(e["type"] == "planned_maintenance" for e in strip_twin(dict(twin, events=twin["events"] + [dict(type="quality_failure")]))["events"])
    m0 = twin["manufacturers"][0]["node_id"]
    ev = to_sim_events([dict(node_id=m0, event_type="quality_failure", onset_day=100, severity=0.8, duration=50, permanent=False,
                             theta_down=0.5, theta_up=0.02, reject_rate=0.3)], twin)[0]
    assert ev["node"] == m0 and abs(ev["floor"] - 0.2) < 1e-12 and ev["start"] == 100 and ev["end"] == 150
    base, out = run(twin, []), run(twin, [ev])
    k = twin["manufacturers"][0]["idx"]
    assert out["c_mfr"][k, 130] < base["c_mfr"][k, 130] - 0.3                          # capacity actually drops at that site
    assert np.allclose(out["c_mfr"][k, :90], base["c_mfr"][k, :90])                    # and not before the onset
    lg = to_sim_events([dict(node_id=m0, event_type="logistics_disruption", onset_day=100, severity=0.2, duration=20, leadtime_mult=2.0)], twin)[0]
    assert lg["loss"] == 0.2 and lg["lt_mult"] == 2.0 and "floor" not in lg
    dc = to_sim_events([dict(node_id=m0, event_type="discontinuation", onset_day=100, severity=1.0, permanent=True, link_id=0)], twin)[0]
    assert dc["node"] == "LINK-0" and dc["end"] is None
    # a regional event on ONE node id leaves other sites in the region untouched
    reg = twin["manufacturers"][0]["region"]
    others = [m for m in twin["manufacturers"][1:] + twin["api_suppliers"] if m["region"] == reg]
    nd = to_sim_events([dict(node_id=m0, event_type="natural_disaster", onset_day=100, severity=0.9, duration=40, theta_down=0.8, theta_up=0.03)], twin)
    o2 = run(twin, nd)
    for m in others:
        arr = "c_mfr" if m in twin["manufacturers"] else "c_api"
        assert np.allclose(o2[arr][m["idx"]], base[arr][m["idx"]])


def test_transform_documented_behaviour():
    F = np.array([[0.1, 0.2, 0.15, 0.7], [0.5, 0.6, 0.7, 0.9]]); base = np.full_like(F, 0.05)
    G, rep = transform(F, base, "scale_1.5", ["manufacturer", "api_supplier"], "learned")
    assert (np.diff(G, axis=1) >= 0).all() and G.max() <= 0.999 and rep["clipped"] == 3 and rep["monotone_fixed"] >= 1      # 1.5 x {0.7, 0.7, 0.9} exceed 0.999
    G2, _ = transform(F, base, "nominal", ["manufacturer", "api_supplier"], "historical")
    assert np.allclose(G2[1], 0.05) and np.allclose(G2[0], np.maximum.accumulate(F[0]))


@need
def test_all_nodes_disrupted_gives_single_no_disruption_scenario(net, gen_fc):
    tb, twin = net; gen, fc = gen_fc
    r = gen.generate(tb, 200, fc, twin=twin, n_scenarios=100, seed=0, active_nodes=list(tb["nodes_v2"].node_id), simulate=True)
    assert len(r.events) == 0 and list(r.events.columns)[:3] == ["scenario_id", "root_id", "shared_root"]
    assert len(r.scenarios) == 1 and r.scenarios.is_no_disruption.all() and r.scenarios.weight.iloc[0] == 1.0
