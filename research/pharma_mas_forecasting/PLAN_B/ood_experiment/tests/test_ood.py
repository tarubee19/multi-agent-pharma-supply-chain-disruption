import os, sys, json, hashlib, glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))); os.environ["GEN"] = "g2"
import numpy as np, pandas as pd, pytest
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
HERE = os.path.join(os.path.dirname(__file__), "..")
@pytest.fixture(scope="module")
def data():
    X = pd.read_parquet(os.path.join(HERE, "data", "planb_ood.parquet")); X = X[X.scenario_id.isin(sorted(X.scenario_id.unique())[:30])].reset_index(drop=True)
    cols = A.feature_cols(X); sc = json.load(open(os.path.join(HERE, "noise_scales.json")))["scales"]; return X, cols, sc
def untouched(X, Xd, cols_changed):
    for c in X.columns:
        if c in cols_changed: continue
        a, b = X[c].to_numpy(), Xd[c].to_numpy()
        assert (a == b).all() or (pd.isna(a) == pd.isna(b)).all() and (a[~pd.isna(a)] == b[~pd.isna(b)]).all(), c
def test_groups_disjoint_and_cover(data):
    X, cols, _ = data; g = T.all_groups(cols); flat = [u for v in g.values() for u in v]
    assert len(flat) == len(set(flat)) and sorted(flat) == sorted(T.dynamic_units(cols)); assert not any(T.is_static(c) for u in flat for c in T.feature_units(cols)[u])
def test_all_scenarios_protect_labels_ids_static(data):
    X, cols, sc = data
    for name in T.SCENARIOS:
        Xd, _ = T.build_scenario(X, cols, name, 2, sc)
        for c in T.PROTECTED + [c for c in cols if T.is_static(c)]: assert (X[c].to_numpy() == Xd[c].to_numpy()).all(), (name, c)
        assert list(Xd.columns) == list(X.columns) and len(Xd) == len(X)
def test_clean_unchanged_and_input_not_mutated(data):
    X, cols, sc = data; X0 = X.copy(deep=True)
    for name in T.SCENARIOS: T.build_scenario(X, cols, name, 3, sc)
    pd.testing.assert_frame_equal(X, X0); Xc, _ = T.build_scenario(X, cols, "clean", 3, sc); assert Xc is X
def test_corr_failure_only_group_columns_nan_and_joint(data):
    X, cols, _ = data; Xd, fail = T.corr_failure(X, cols, 0.5, 11); G = T.all_groups(cols); un = T.feature_units(cols); nets, inv = T.net_index(X)
    assert not fail.all(axis=1).any()                                   # at least one group always survives
    for j, g in enumerate(G):
        cc = [c for u in G[g] for c in un[u]]; failed = fail[g].to_numpy()[inv]
        for c in cc:
            nan = Xd[c].isna().to_numpy(); assert nan[failed].all(); assert (nan[~failed] == X[c].isna().to_numpy()[~failed]).all()       # failed rows fully NaN; others unchanged-NaN
            assert (Xd[c].to_numpy()[~failed] == X[c].to_numpy()[~failed])[~X[c].isna().to_numpy()[~failed]].all()
    untouched(X, Xd, [c for g in G.values() for u in g for c in un[u]])
def test_corr_failure_is_joint_not_independent(data):
    X, cols, _ = data; Xd, fail = T.corr_failure(X, cols, 0.5, 5); nets, inv = T.net_index(X); a = Xd["batch_reject_rate__last"].isna().to_numpy(); b = Xd["release_delay_days__d30"].isna().to_numpy()
    q = fail["quality_measurement"].to_numpy()[inv]; assert (a[q] == True).all() and (b[q] == True).all()
def test_stale_uses_only_past_same_node_rows(data):
    X, cols, _ = data; Xd, H = T.stale(X, cols, 0.5, 2, 7); pos, o = T.row_in_node(X); ok = pos >= 2; un = T.dynamic_units(cols); nets, inv = T.net_index(X)
    key = X.scenario_id + "|" + X.node_id; idx = {(k, t): i for i, (k, t) in enumerate(zip(key, X.t))}; names = list(un); rng = np.random.default_rng(0)
    for i in rng.choice(np.where(ok)[0], 300, replace=False):
        for j, u in enumerate(names):
            c = un[u][0]
            if H.iloc[inv[i], j]:
                src = idx[(key.iloc[i], X.t.iloc[i] - 28)]; assert src < i or X.t.iloc[src] < X.t.iloc[i]
                a, b = Xd[c].iloc[i], X[c].iloc[src]; assert (np.isnan(a) and np.isnan(b)) or a == b
            else:
                a, b = Xd[c].iloc[i], X[c].iloc[i]; assert (np.isnan(a) and np.isnan(b)) or a == b
    untouched(X, Xd, [c for v in un.values() for c in v])
def test_stale_fraction_exact_and_valid_rows(data):
    X, cols, _ = data; _, H = T.stale(X, cols, 0.25, 1, 3); n = len(T.dynamic_units(cols)); assert (H.sum(1) == int(np.floor(0.25 * n + .5))).all()
    v = T.valid_rows(X); assert v.sum() == len(X) - 4 * X.groupby(["scenario_id", "node_id"]).ngroups
def test_bias_exact_affine_consistency(data):
    X, cols, _ = data; b = 0.3; Xd = T.bias(X, cols, b); s = "otif_rate"; x = X[f"{s}__last"].to_numpy(); y = Xd[f"{s}__last"].to_numpy(); ok = ~np.isnan(x)
    assert np.allclose(y[ok], 1 - (1 - x[ok]) * (1 - b), atol=1e-5) and (y[ok] <= 1).all()
    d_x = X[f"{s}__last"] - X[f"{s}__mean30"]; fin = ok & np.isfinite(d_x.to_numpy()); assert fin.sum() > 100 and np.allclose((Xd[f"{s}__last"] - Xd[f"{s}__mean30"]).to_numpy()[fin], (0.7 * d_x).to_numpy()[fin], atol=1e-5)    # d30 = last - mean30 stays consistent
    for c in ("otif_rate__z", "otif_rate__age", "otif_rate__n90", "otif_rate__never"): assert np.array_equal(X[c].to_numpy(), Xd[c].to_numpy(), equal_nan=True)
    assert np.array_equal(np.isnan(X["otif_rate__last"]), np.isnan(Xd["otif_rate__last"]))
    changed = [f"{s}__{x}" for s in T.BIAS_SIGNALS for x in T.SUFFIX_LEVEL + T.SUFFIX_SCALE]; untouched(X, Xd, changed)
def test_noise_respects_ranges_and_only_last_d30(data):
    X, cols, sc = data; Xd = T.noise(X, cols, 1.0, sc, 9)
    assert Xd["otif_rate__last"].dropna().between(0, 1).all() and (Xd["batch_reject_rate__last"].dropna() >= 0).all() and Xd["credit_risk_score__last"].dropna().between(0, 100).all()
    ok = ~X["fulfil_cv__last"].isna(); dl = (Xd["fulfil_cv__last"] - X["fulfil_cv__last"])[ok]; dd = (Xd["fulfil_cv__d30"] - X["fulfil_cv__d30"])[ok & ~X["fulfil_cv__d30"].isna()]
    assert np.allclose(dl[dd.index.intersection(dl.index)], dd, atol=1e-5) and dl.abs().max() > 0
    assert np.array_equal(np.isnan(X["fulfil_cv__last"]), np.isnan(Xd["fulfil_cv__last"]))
    for s in ("deviations", "open_investigations", "utilisation"): assert np.array_equal(X[f"{s}__last"].to_numpy(), Xd[f"{s}__last"].to_numpy(), equal_nan=True)
    untouched(X, Xd, [f"{s}__{x}" for s in T.NOISE_SIGNALS for x in ("last", "d30")])
def test_identical_realisation_across_calls_and_differs_across_seeds(data):
    X, cols, sc = data
    for name in T.SCENARIOS[1:]:
        a, _ = T.build_scenario(X, cols, name, 2, sc); b, _ = T.build_scenario(X, cols, name, 2, sc); pd.testing.assert_frame_equal(a, b)
    a, _ = T.build_scenario(X, cols, "noise_k50", 2, sc); b, _ = T.build_scenario(X, cols, "noise_k50", 3, sc); assert not a.equals(b)
def test_eval_split_independent_of_other_splits():
    X = pd.read_parquet(os.path.join(HERE, "data", "planb_ood.parquet"), columns=["scenario_id"]); ids = set(X.scenario_id)
    for sp in ("train", "val", "test", "confirm", "confirm2", "planb_pilot", "planb_confirm"):
        assert not ids & set(pd.read_parquet(os.path.join(A.G2DIR, f"{sp}.parquet"), columns=["scenario_id"]).scenario_id), sp
def test_existing_artifacts_unchanged_manifest():
    man = os.path.join(HERE, "results", "artifact_manifest.sha256")
    if not os.path.exists(man): pytest.skip("manifest not yet written")
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    for line in open(man):
        h, p = line.rstrip("\n").split("  ", 1); assert hashlib.sha256(open(os.path.join(root, p), "rb").read()).hexdigest()[:16] == h, p
