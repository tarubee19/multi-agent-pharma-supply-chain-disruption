"""Benchmark harness tests (docs/BENCHMARK_SPEC.md). Uses val data and synthetic fixtures only; never the test split."""
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from mapsc.agents_v2.safety_agent import UnauthorisedExecution
from mapsc.benchmarks import data as D
from mapsc.benchmarks import forecasting as F
from mapsc.benchmarks import hao as H
from mapsc.benchmarks import hao_sim as HS
from mapsc.benchmarks import recovery as R
from mapsc.benchmarks import selection as SEL
from mapsc.benchmarks.changepoint import changepoints, pelt
from mapsc.benchmarks.detectors import (HaoBrintrupRecurrenceMAS, LocalThresholdDetector, MapscDetector, ffill_past,
                                        observed_by_hook)
from mapsc.benchmarks.interfaces import Alert, BaseEventDetector, BaseForecaster, BaseRecoveryPolicy
from mapsc.forecast.dataset import DAYS
from mapsc.forecast.features import build_features, observable_tables
from mapsc.sim2 import asof

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(D.DATA, "val", "alerts_v2.parquet")),
                                reason="v2 data not generated")
ROOT = D.ROOT
NET = 31                                    # a val network with a confirmed disruption after day 180
_C = {}


def val():
    if "tb" not in _C:
        _C["tb"] = D.tables("val")
    return _C["tb"]


def net(i=NET):
    s = D.sid("val", i)
    return s, D.subset(val(), [s])


def default_run():
    if "run" not in _C:
        from mapsc.closedloop.world import World
        _C["world"] = World("val", NET)
        _C["run"] = _C["world"].run(None)
    return _C["world"], _C["run"]


def fake_graph():
    return dict(nodes=["API-A", "MFR-X", "MFR-Y"], mfr=["MFR-X", "MFR-Y"], api=["API-A"],
                edges=[("API-A", "MFR-X"), ("API-A", "MFR-Y"), ("MFR-X", "BUYER"), ("MFR-Y", "BUYER")],
                tier={}, region={"MFR-X": "EU", "MFR-Y": "EU", "API-A": "IN"})


# ------------------------------------------------------------------------------------------------ 1 adapters
def test_adapters_implement_interfaces_and_wrap_phase3_unchanged():
    X = F.cached_rows("val").head(50)
    m = F.Phase3Forecaster()
    assert isinstance(m, BaseForecaster)
    p = m.predict_proba(X)
    direct = m.fc.predict_features(X)
    for h in (7, 14, 30, 60):
        a = direct[direct.horizon == h].set_index(["scenario_id", "node_id", "t"]).p_cal
        b = pd.Series(p[h], index=pd.MultiIndex.from_frame(X[["scenario_id", "node_id", "t"]]))
        np.testing.assert_allclose(b.sort_index().to_numpy(), a.sort_index().to_numpy())
    assert issubclass(HaoBrintrupRecurrenceMAS, BaseEventDetector) and issubclass(LocalThresholdDetector, BaseEventDetector)
    assert issubclass(MapscDetector, BaseEventDetector) and issubclass(R.SsDualSourcing, BaseRecoveryPolicy)
    assert R.DefaultBuyer().act({}) is None


# ------------------------------------------------------------------------------------------------ 2 shapes / horizons
def test_forecaster_output_shapes_and_horizons():
    X = F.cached_rows("val")
    sample = X.sample(3000, random_state=0).reset_index(drop=True)
    p = F.Phase3Forecaster().predict_proba(sample)
    assert sorted(p) == [7, 14, 30, 60]
    assert all(len(v) == len(sample) and ((v >= 0) & (v <= 1)).all() for v in p.values())
    cols = F.columns(X)
    assert cols[-2:] == ["tier", "region"] and not any(c.startswith(("y", "days_to", "true_", "label_")) for c in cols)
    from mapsc.forecast.train import logistic
    m = F.SklearnForecaster("t", {"c": lambda c: logistic(c, C=0.1)}).fit(sample, sample, cols, log=lambda s: None)
    q = m.predict_proba(sample.head(20))
    assert sorted(q) == [7, 14, 30, 60] and all(v.shape == (20,) for v in q.values())


# ------------------------------------------------------------------------------------------------ 3 as-of
def test_point_in_time_rule_and_split_lock():
    df = pd.DataFrame(dict(observation_time=[1, 5, 9]))
    assert asof.available(df, 5).observation_time.tolist() == [1, 5]
    for split in ("test", "test_ood_severe"):
        with pytest.raises(D.SplitLocked):
            D.tables(split)
        with pytest.raises(D.SplitLocked):
            D.daily(split, "product_daily", ["day"])
    for col in ("true_inventory", "label_shortage"):
        with pytest.raises(PermissionError):
            D.daily("val", "product_daily", ["day", col])
    with pytest.raises(PermissionError):
        D.privileged_daily("val", "link_daily", ["day", "label_disrupted"])
    obs = observable_tables(val())
    assert not any(asof.is_hidden(c) for t in obs.values() for c in t.columns)


def test_asof_features_ignore_future_and_hidden_columns():
    """Covers the inputs of Phase 3, logistic, GBDT, GRU rows and the specialists (all use build_features)."""
    s, tb = net()
    nodes = tb["nodes_v2"][["scenario_id", "node_id"]].sort_values(["scenario_id", "node_id"])
    t = 300
    a = build_features(tb, nodes, [t])
    bad = dict(tb)
    sig = tb["signals"].copy()
    sig.loc[sig.observation_time > t, "value"] = 1e6
    al = tb["alerts_v2"].copy()
    al.loc[al.observation_time > t, "reported_category"] = "warning_letter"
    al["true_event_id"] = 123
    al["true_is_false_alarm"] = True
    bad["signals"], bad["alerts_v2"] = sig, al
    pd.testing.assert_frame_equal(a, build_features(bad, nodes, [t]))
    cut = dict(tb, signals=tb["signals"][tb["signals"].observation_time <= t],
               alerts_v2=tb["alerts_v2"][tb["alerts_v2"].observation_time <= t])
    pd.testing.assert_frame_equal(a, build_features(cut, nodes, [t]))


# ------------------------------------------------------------------------------------------------ 4 GRU windows
def test_gru_sequence_windows_are_causal(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CACHE", str(tmp_path))
    path, meta = F.store_paths("val")
    weeks = len(DAYS)
    arr = np.zeros((2, weeks, 1), np.float32)
    arr[0, :, 0] = np.arange(weeks)
    arr[1, :, 0] = 1000 + np.arange(weeks)
    np.save(path, arr)
    pd.DataFrame(dict(scenario_id=["val-00000"] * 2, node_id=["API-A", "MFR-X"], tier=["api", "mfr"],
                      region=["IN", "EU"])).to_parquet(meta, index=False)
    rows = pd.DataFrame(dict(scenario_id=["val-00000"] * 2, node_id=["MFR-X", "API-A"], t=[DAYS[20], DAYS[3]]))
    x, valid, _ = F.SeqData("val", rows).window(np.array([0, 1]))
    assert x.shape == (2, F.SEQ_STEPS, 1)
    np.testing.assert_array_equal(x[0, :, 0], 1000 + np.arange(8, 21))          # weeks 8..20, nothing later
    assert valid[1].tolist() == [False] * 9 + [True] * 4
    np.testing.assert_array_equal(x[1, 9:, 0], [0, 1, 2, 3])
    assert np.isnan(x[1, :9, 0]).all()


# ------------------------------------------------------------------------------------------------ 5 Hao windows
def _toy_series(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return {f"n{k}": rng.normal(100, 5, n).cumsum() / 10 for k in range(4)}


def test_hao_windows_and_alerts_are_causal():
    series = _toy_series()
    peers = {1: sorted(series)}
    days = np.arange(2, 200, 7)
    cfg = H.HaoConfig(L=20)
    a = H.detect(series, peers, {}, sorted(series), days, cfg)
    changed = {k: v.copy() for k, v in series.items()}
    for v in changed.values():
        v[101:] = 1e5
    b = H.detect(changed, peers, {}, sorted(series), days, cfg)
    k = int((days <= 100).sum())
    assert a[:k] == b[:k]
    sa = H.similarity_series(series, peers, days, 20, 2, 1, 0.1)[1][1]
    sb = H.similarity_series(changed, peers, days, 20, 2, 1, 0.1)[1][1]
    np.testing.assert_array_equal(sa[:k], sb[:k])
    x = np.array([np.nan, 1.0, np.nan, 3.0])
    np.testing.assert_array_equal(ffill_past(x)[1:], [1.0, 1.0, 3.0])
    np.testing.assert_array_equal(observed_by_hook(np.array([5.0, 6.0, 7.0]))[1:], [5.0, 6.0])   # day t sees t-1


# ------------------------------------------------------------------------------------------------ Hao verification
def test_hao_building_blocks():
    rng = np.random.default_rng(0)
    w = rng.normal(size=30)
    p = H.degree_distribution(w, m=2, tau=1, rho=0.1)
    assert abs(p.sum() - 1) < 1e-12 and len(p) == 29
    assert H.similarity(p, p) == pytest.approx(1.0)
    assert H.similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    step = np.concatenate([rng.normal(0, 0.1, 40), rng.normal(3, 0.1, 40)])
    assert changepoints(step) == [40]
    assert pelt(np.ones(30), 1.0)[0] == []
    # two blocks of peers: the affected set of node 0 is its own block
    S = np.full((4, 4), 0.1)
    S[:2, :2] = S[2:, 2:] = 0.95
    assert H.affected_set(S, 0, eta=0.5) == {0, 1}
    # hierarchy: p -> {c1, c2}; both children report and p is quiet -> p's outgoing edges are the candidates
    children = {"p": ["c1", "c2"], "g": ["p"]}
    e = H.localise(["c1", "c2", "p", "g"], children, {"c1": {"c1", "c2"}}, theta=0.5)
    assert set(e) == {("p", "c1"), ("p", "c2")}
    # p's own group explains the children -> evidence moves upstream instead of marking p's edges
    e = H.localise(["c1", "c2", "p", "g"], children, {"c1": {"c1", "c2"}, "p": {"p"}}, theta=0.5)
    assert set(e) == {("g", "p")}


def test_hao_on_paper_style_four_tier_simulator():
    """Deterministic verification fixture (owner decision 1). Accuracy numbers are reported separately in
    results/benchmark/hao_fidelity.json; no performance threshold is asserted here."""
    a, b = HS.simulate(7), HS.simulate(7)
    np.testing.assert_array_equal(a.series, b.series)
    assert a.true_edge == b.true_edge and a.edges == b.edges
    sizes = [(a.tier == k).sum() for k in (1, 2, 3, 4)]
    assert all(10 <= n <= 20 for n in sizes)
    assert all(a.tier[buyer] == a.tier[sup] + 1 for sup, buyer in a.edges)
    assert abs(a.final_inventory_check) < 1e-6 and (a.series >= -1e-9).all()
    assert a.shipments[a.true_edge][a.t0:].sum() == 0                      # complete disruption of the injected edge
    assert HS.simulate(7, alpha=0.0).shipments[a.true_edge][a.t0:].sum() >= 0
    np.testing.assert_array_equal(HS.simulate(7, alpha=0.5).series[:, :a.t0], a.series[:, :a.t0])
    peers, children, order = a.graph()
    series = {f: a.series[f] for f in range(len(a.tier))}
    days = np.arange(19, 100, 3)
    cfg = H.HaoConfig(L=20, recent=15, history=100)
    r1 = H.detect(series, peers, children, order, days, cfg)
    r2 = H.detect(series, peers, children, order, days, cfg)
    assert r1 == r2
    assert all(set(x["edges"]) <= set(a.edges) for x in r1)


# ------------------------------------------------------------------------------------------------ 6 no future info
def test_detection_and_recovery_inputs_ignore_future():
    x = np.random.default_rng(1).normal(100, 10, 730)
    y = x.copy()
    y[401:] = 0.0
    det = LocalThresholdDetector.__new__(LocalThresholdDetector)
    det.q = 0.05
    np.testing.assert_array_equal(det.breaches(x)[:401], det.breaches(y)[:401])
    world, out = default_run()
    t = 300
    changed = dict(out, link={k: v.copy() for k, v in out["link"].items()},
                   product={k: v.copy() for k, v in out["product"].items()})
    for tbl in ("link", "product"):
        for v in changed[tbl].values():
            v[:, t:] = 9e9
    a, b = world.observe(out, t), world.observe(changed, t)
    for k in ("orders", "receipts", "outstanding", "inventory", "demand"):
        np.testing.assert_array_equal(a[k], b[k])
        assert a[k].shape[1] == t


def test_mapsc_detector_uses_only_the_cycle_of_the_day(tmp_path):
    import joblib
    cyc = lambda t, p: dict(t=t, p30=dict(zip(["API-A", "MFR-X", "MFR-Y"], p)), ncorr_r1={"MFR-X": 1},
                            ncorr={"MFR-X": 0}, evidence={}, confirmed=[])
    joblib.dump([cyc(121, [0.0, 0.08, 0.0]), cyc(128, [0.0, 0.5, 0.0])], tmp_path / "val-00000.joblib")
    mk = lambda arm, w: MapscDetector({"val-00000": fake_graph()}, arm, w=w, threshold=0.1, trace_dir=str(tmp_path))
    assert [a.day for a in mk("M1", 1.0).detect_and_localize("val-00000")] == [128]   # M1 ignores evidence
    m2 = mk("M2", 1.0).detect_and_localize("val-00000")                                # round-1 corroboration
    assert [a.day for a in m2] == [121, 128] and set(m2[0].edges) == {("MFR-X", "BUYER")}
    assert [a.day for a in mk("M3", 1.0).detect_and_localize("val-00000")] == [128]    # final summary (defect D1)
    assert all(isinstance(a, Alert) for a in m2)


# ------------------------------------------------------------------------------------------------ 7 / 8 physics
def test_inventory_non_negative_and_mass_balance():
    world, out = default_run()
    inv = out["product"]["inventory"]
    lp = np.array([L["product"] for L in world.sc["links"]])
    rec = np.zeros_like(inv)
    np.add.at(rec, lp, out["link"]["receipts"])
    assert (inv >= -1e-6).all() and (out["product"]["unmet"] >= -1e-6).all()
    np.testing.assert_allclose(out["product"]["dispensed"] + out["product"]["unmet"], out["product"]["demand"], rtol=1e-9)
    np.testing.assert_allclose(inv[:, 1:], inv[:, :-1] + rec[:, 1:] - out["product"]["dispensed"][:, 1:], atol=1e-6)


def test_capacity_and_transit_constraints():
    world, out = default_run()
    link = out["link"]
    assert (link["production"] <= link["cap_eff"] * out["Kcap"][:, None] + 1e-6).all()
    assert (link["shipments"] >= -1e-9).all() and (link["fg"] >= -1e-6).all()
    arrived = np.cumsum((link["receipts"] + link["damaged"])[:, 1:], axis=1)
    possible = link["in_transit"][:, :1] + np.concatenate(
        [np.zeros((len(arrived), 1)), np.cumsum(link["shipments"][:, 1:-1], axis=1)], axis=1)
    assert (arrived <= possible + 1e-5).all()                       # nothing arrives on the day it is shipped


# ------------------------------------------------------------------------------------------------ 9 safety / compliance
class _P:
    def __init__(self):
        self.links = pd.DataFrame(dict(product=[0, 0], mfr=["MFR-X", "MFR-Y"], api=["API-A", "API-B"], share0=[0.5, 0.5]))
        self.products = [0]


def test_heuristic_policies_cannot_bypass_hold_or_inactive_rules():
    p = _P()
    want = dict(shares=np.array([[0.9], [0.1]]), m=np.array([[5.0]]))
    held, active = {"MFR-X"}, np.array([True, True])
    assert R.violations(want, p, held, active) > 0
    got = R.comply(want, p, held, active)
    assert R.violations(got, p, held, active) == 0
    assert got["shares"][0, 0] <= 0.5 + 1e-9 and got["shares"].sum() == pytest.approx(1.0) and got["m"][0, 0] == 3.0
    off = R.comply(want, p, set(), np.array([False, True]))
    assert off["shares"][0, 0] == 0 and off["shares"][1, 0] == pytest.approx(1.0)


def test_execution_requires_authorisation():
    from mapsc.closedloop.diagnosis import DurationModel
    from mapsc.closedloop.world import World
    from mapsc.forecast.scenario_adapter import network_twin
    s, tb = net()
    dur = DurationModel(pd.read_parquet(os.path.join(D.DATA, "train", "events.parquet")))
    run = R.ReactiveRunner(World("val", NET), network_twin("val", NET), tb, F.Phase3Forecaster().fc, dur,
                           network_index=NET)
    with pytest.raises(UnauthorisedExecution):
        run.ctx.gateway.commit(None, None, None)
    assert run.ctx.gateway.log == []


# ------------------------------------------------------------------------------------------------ 10 / 11 selection
def _c(name, crit=10, total=100, cost=50, expired=1.0, violations=0):
    return dict(name=name, unmet_critical=crit, unmet_total=total, cost=cost, expired=expired, violations=violations)


def test_lexicographic_rule_edge_cases():
    sel = lambda cs: SEL.select(cs, baseline_w=1.0, eps=0.5)["selected"]
    assert sel([_c("cheap_infeasible", crit=0, total=0, cost=0, violations=1), _c("ok")]) == "ok"
    assert sel([_c("x", violations=2)]) is None
    assert sel([_c("wasteful", crit=0, expired=1.6), _c("ok")]) == "ok"
    assert sel([_c("wasteful", expired=9.0)]) is None
    assert sel([_c("a", crit=10, total=200), _c("b", crit=20, total=100)]) == "a"          # critical first
    assert sel([_c("best", total=100, cost=90), _c("near", total=100.9, cost=10)]) == "near"  # within 1 %
    assert sel([_c("best", total=100, cost=90), _c("far", total=102, cost=10)]) == "best"
    assert sel([_c("edge", expired=1.5)]) == "edge"                                          # W == baseline + eps


def test_expiry_tolerance_calculation_and_failure():
    w = np.array([[10.0, 12.0, 11.0], [5.0, 5.0, 9.0]])
    assert SEL.epsilon_w(w) == pytest.approx(np.percentile([2, 1, 1, 0, 4, 4], 95))
    assert SEL.epsilon_w(None) is None and SEL.epsilon_w([[np.nan, 1.0]]) is None
    assert SEL.epsilon_w(np.zeros((3, 1))) is None
    for kw in (dict(baseline_w=None, eps=None), dict(baseline_w=1.0, eps=None)):
        with pytest.raises(SEL.NoTolerance):
            SEL.select([_c("a")], **kw)
    with pytest.raises(SEL.NoTolerance):
        SEL.select([_c("a", expired=None)], baseline_w=1.0, eps=0.5)
    world, out = default_run()
    assert R.outcome(world, out, None, 200)["expired_units"] is None


# ------------------------------------------------------------------------------------------------ 12 pairing
def test_worlds_events_and_results_are_paired():
    from mapsc.closedloop.world import World
    a, b = World("val", NET), World("val", NET)
    oa, ob = a.observe(a.run(None), 250), b.observe(b.run(None), 250)
    np.testing.assert_array_equal(oa["inventory"], ob["inventory"])
    np.testing.assert_array_equal(oa["receipts"], ob["receipts"])
    s, tb = net()
    g = {s: D.graph(tb, s)}
    assert D.truth_events("val", [s], g)[0] == D.truth_events("val", [s], g)[0]
    f = os.path.join(D.OUT, "detection_events.csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        keys = {m: set(zip(x.scenario_id, x.onset, x.type)) for m, x in d.groupby("method")}
        assert len({frozenset(v) for v in keys.values()}) == 1
    f = os.path.join(D.OUT, "recovery_closed_rows.csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        assert len({frozenset(zip(x.i, x.t0)) for _, x in d.groupby("policy")}) == 1


# ------------------------------------------------------------------------------------------------ 13 preservation
def test_frozen_phase7r_code_and_results_unchanged():
    paths = ["mapsc", ":(exclude)mapsc/benchmarks", "results/v2", "results/v7r", "tests",
             ":(exclude)tests/test_benchmark_harness.py"]
    r = subprocess.run(["git", "diff", "--stat", "v2-phase7r", "--"] + paths, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("tag v2-phase7r not available")
    assert r.stdout.strip() == "", r.stdout
    new = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "mapsc", "results/v2", "results/v7r"],
                         cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert all(p.startswith("mapsc/benchmarks/") for p in new), new


def test_event_without_downstream_link_has_undefined_edge_metrics():
    """A failed node that supplies nobody cannot be localised on edges; it must not score zero (or crash)."""
    from mapsc.benchmarks import detection_eval as E
    from mapsc.benchmarks.interfaces import Alert

    event = dict(scenario_id="val-00000", onset=300, type="quality_failure", nodes=["X"], edges=set(), end=320)
    active = {("val-00000", "X"): np.zeros(720, dtype=bool)}
    for alerts in ([], [Alert("val-00000", 303, {"X": 1.0}, {})]):
        rows, _ = E.score_network(alerts, [event], active, ["X"])
        assert rows[0]["detected"] == len(alerts)
        for k in ("edge_precision", "edge_recall", "edge_f1", "edge_exact", "edge_partial"):
            assert np.isnan(rows[0][k])


def test_fast_cluster_bootstrap_metrics_match_sklearn():
    """The sort-once metrics must equal scikit-learn's weighted ones, including tied scores."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    from mapsc.benchmarks import stats as S

    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.1).astype(int)
    p = np.round(np.clip(0.1 + 0.2 * y + rng.normal(0, 0.1, 3000), 0.001, 0.999), 2)       # many ties
    w = rng.integers(0, 4, 3000).astype(float)
    got = S._Ranked(y, p).metrics(w)
    assert got["auprc"] == pytest.approx(average_precision_score(y, p, sample_weight=w))
    assert got["auroc"] == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert got["log_loss"] == pytest.approx(log_loss(y, p, sample_weight=w, labels=[0, 1]))
    assert got["brier"] == pytest.approx(brier_score_loss(y, p, sample_weight=w))
    point, ci, paired = S.cluster_bootstrap_metrics(np.arange(3000) // 100, y, dict(a=p, b=p), "a", B=20)
    assert paired["a - b"]["auprc"]["p_boot"] == 1.0                       # identical models: p capped at 1
    assert paired["a - b"]["auprc"]["diff"] == 0 and ci["a"]["auroc"][0] <= point["a"]["auroc"] <= ci["a"]["auroc"][1]


def test_comply_does_not_raise_a_share_when_every_source_is_held():
    from types import SimpleNamespace

    links = pd.DataFrame(dict(product=[0, 0], share0=[0.7, 0.3], mfr=["M1", "M2"], api=["A1", "A2"]))
    pdata = SimpleNamespace(links=links, products=["p"])
    held, active = {"M1", "M2"}, np.array([True, True])
    asked = dict(shares=np.array([[0.5], [0.5]]), m=np.array([[2.0]]))          # moves share onto the second held source
    out = R.comply(asked, pdata, held, active)
    assert np.isnan(out["shares"]).all()                                        # no override: current split stays
    assert R.violations(out, pdata, held, active) == 0


def test_buffer_control_is_constant_non_predictive_and_within_limits():
    from mapsc.closedloop.diagnosis import DurationModel
    from mapsc.closedloop.world import World
    from mapsc.forecast.scenario_adapter import network_twin

    s, tb = net()
    twin = network_twin("val", NET)
    dur = DurationModel(pd.read_parquet(os.path.join(D.DATA, "train", "events.parquet")))
    fc = F.Phase3Forecaster().fc

    def runner(cls, tables, **kw):
        return cls(World("val", NET), twin, tables, fc, dur, network_index=NET, **kw)

    full = runner(R.BufferRunner, tb, k=1.7)
    assert set(full.buffer["m"]) == set(range(len(twin["products"]))) and set(full.buffer["m"].values()) == {1.7}
    crit = runner(R.BufferRunner, tb, k=1.7, critical_only=True)
    assert set(crit.buffer["m"]) == {p for p, x in enumerate(twin["products"]) if x["critical"]}
    # no data reaches the floor: removing every alert and signal leaves it unchanged
    blind = dict(tb, alerts_v2=tb["alerts_v2"].iloc[:0], signals=tb["signals"].iloc[:0])
    assert runner(R.BufferRunner, blind, k=1.7).buffer == full.buffer
    for bad in (0.9, 3.1):
        with pytest.raises(ValueError):
            runner(R.BufferRunner, tb, k=bad)


def test_buffer_control_equals_reactive_recovery_at_k_one_and_spends_more_above_it():
    from mapsc.closedloop.diagnosis import DurationModel
    from mapsc.closedloop.world import World
    from mapsc.forecast.scenario_adapter import network_twin

    s, tb = net()
    twin = network_twin("val", NET)
    dur = DurationModel(pd.read_parquet(os.path.join(D.DATA, "train", "events.parquet")))
    fc = F.Phase3Forecaster().fc
    res = {}
    for name, k in (("recovery_lp", None), ("buffer_uniform", 1.0), ("buffer_uniform", 2.0)):
        world = World("val", NET)
        out, run = R.run_policy(name, world, twin, tb, fc, dur, 180, NET, ss_params=k and dict(k=k), W=10)
        res[k] = R.outcome(world, out, twin, 180, W=10)
        # the control keeps the frozen graph, so every recovery decision still passes compliance and safety
        assert all("safety" in c["path_b"] for c in run.trace if c["executed"])
    for key in ("unmet_total", "unmet_critical", "economic_cost"):
        assert res[1.0][key] == pytest.approx(res[None][key])
    assert res[2.0]["economic_cost"] > res[1.0]["economic_cost"]


def test_test_split_is_locked_without_the_one_off_unlock():
    if D.UNLOCK_TEST:
        pytest.skip("BENCH_UNLOCK_TEST is set in this process")
    for split in ("test", "test_ood_network", "test_ood_noise"):
        with pytest.raises(D.SplitLocked):
            D.check_split(split)
    assert D.check_split("val") == "val" and D.ALLOWED == ("train", "val")
