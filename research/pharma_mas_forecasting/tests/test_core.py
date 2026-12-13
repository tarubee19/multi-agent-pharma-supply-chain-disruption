import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import numpy as np, pandas as pd, pytest
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.coordination.coordinator import Coordinator, SPECS, explain_row, logit
from research.pharma_mas_forecasting.src.fusion import meta as M
from research.pharma_mas_forecasting.src.evaluation import metrics as EM

CACHE = os.path.join(A.CACHE, "val.parquet")
pytestmark = pytest.mark.skipif(not os.path.exists(CACHE), reason="val feature table not built (run build_tables.py)")


@pytest.fixture(scope="module")
def X():
    d = pd.read_parquet(CACHE); ids = sorted(d.scenario_id.unique())[:20]
    return d[d.scenario_id.isin(ids)].reset_index(drop=True)


def fake_find(n, rng):
    f = {k: rng.random((n, 6)).astype(np.float32) * 0.2 + 0.01 for k in ("basic", "deep")}
    f.update(stale=rng.random((n, 6)).astype(np.float32) * 90, missing=rng.random((n, 6)).astype(np.float32), evidence=np.ones((n, 6), np.float32))
    return f


def coord(budget=2):
    c = Coordinator(budget=budget); c.thr = {30: {s: logit(np.array(0.1)).item() for s in SPECS}}; return c


def test_partition_complete_disjoint(X):
    cols = A.feature_cols(X); g, orphan = A.specialist_columns(cols)
    assert not orphan and sorted(sum(g.values(), [])) == sorted(cols) and len(cols) == len(set(cols))


def test_no_hidden_or_forbidden_features(X):
    from mapsc.sim2.asof import is_hidden
    cols = A.feature_cols(X)
    assert not any(is_hidden(c) for c in cols) and not {"t", "node_id", "scenario_id", "days_to_onset"} & set(cols)
    assert not any(c.startswith(("y7", "y14", "y30", "y60")) for c in cols)


def test_followup_budget_is_bounded(X):
    rng = np.random.default_rng(0)
    for b in (0, 1, 2, 6):
        out = coord(b).coordinate(30, fake_find(len(X), rng), np.ones((len(X), 6), np.float32), X)
        assert out["_queried"].sum(1).max() <= b


def test_unavailable_specialist_is_masked_and_isolated(X):
    rng = np.random.default_rng(1); f = fake_find(len(X), rng); av = np.ones((len(X), 6), np.float32); av[:, 2] = 0
    o1 = coord().coordinate(30, f, av, X)
    f2 = {k: v.copy() for k, v in f.items()}
    for k in f2: f2[k][:, 2] = rng.random(len(X))                    # change the failed agent's findings arbitrarily
    o2 = coord().coordinate(30, f2, av, X)
    assert np.isnan(o1["lp_operations"]).all()
    for k in o1:
        if not k.startswith("_"): np.testing.assert_allclose(o1[k], o2[k], equal_nan=True, err_msg=k)


def test_row_independence_no_cross_row_leakage(X):
    rng = np.random.default_rng(2); f = fake_find(len(X), rng); av = np.ones((len(X), 6), np.float32)
    full = coord().coordinate(30, f, av, X); idx = np.arange(0, len(X), 3)
    part = coord().coordinate(30, {k: v[idx] for k, v in f.items()}, av[idx], X.iloc[idx].reset_index(drop=True))
    for k in ("lp_max", "n_elevated", "con_total", "stale_mean", "n_queried"):
        np.testing.assert_allclose(full[k][idx], part[k], equal_nan=True, err_msg=k)


def test_coordinator_emits_features_not_probabilities(X):
    rng = np.random.default_rng(3); out = coord().coordinate(30, fake_find(len(X), rng), np.ones((len(X), 6), np.float32), X)
    assert not any(k in ("p", "prob", "probability") for k in out)
    rec = explain_row(X, 0, fake_find(len(X), rng), np.ones((len(X), 6), np.float32), np.full(len(X), 0.07), 30)
    assert rec["probability"] == 0.07 and rec["as_of_day"] == int(X.t[0]) and len(rec["specialists"]) == 6


def test_late_mean_bounds():
    rng = np.random.default_rng(4); p = rng.random((100, 6)) * 0.5 + 0.01; av = np.ones((100, 6))
    m = M.late_mean(p, av); assert (m >= p.min(1) - 1e-9).all() and (m <= p.max(1) + 1e-9).all()


def test_availability_matrix_persistent_per_network(X):
    av = SY.avail_matrix(X, 0.5, 0)
    assert all(len(np.unique(av[X.scenario_id == s], axis=0)) == 1 for s in X.scenario_id.unique())
    assert SY.avail_matrix(X, 0.0, 0).min() == 1


def test_paired_bootstrap_identical_predictions_zero_diff():
    rng = np.random.default_rng(5); n = 4000; g = np.repeat(np.arange(40), 100); p = rng.random(n) * 0.2; y = (rng.random(n) < p).astype(int)
    r = EM.PairedBoot(g, y, B=200, B_rank=50).compare(p, p)
    assert all(abs(v["diff"]) < 1e-12 and v["ci_low"] == 0 == v["ci_high"] for v in r.values())


def test_mask_columns_hides_group(X):
    cols = A.feature_cols(X); g, _ = A.specialist_columns(cols); av = np.ones((len(X), 6), np.float32); av[:, 0] = 0
    Xm = SY.mask_columns(X, av, g)
    assert Xm[[c for c in g["weather"]]].isna().all().all() and X[g["weather"]].notna().any().any()
