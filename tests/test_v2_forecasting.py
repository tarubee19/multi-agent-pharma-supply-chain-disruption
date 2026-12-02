"""Phase 3 leakage, integrity and reproducibility tests (numbering follows the Phase 3 brief, section 12)."""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mapsc.forecast import calibration as cal  # noqa: E402
from mapsc.forecast import train as tr  # noqa: E402
from mapsc.forecast.dataset import DAYS, STATIC_TABLES, check_table, feature_columns, load_tables  # noqa: E402
from mapsc.forecast.features import build_features  # noqa: E402
from mapsc.forecast.labels import embargo_mask  # noqa: E402
from mapsc.sim2.asof import is_hidden  # noqa: E402

DATA = os.path.join(ROOT, "data_v2")
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(DATA, "val")), reason="v2 data not generated")


@pytest.fixture(scope="module")
def small():
    tb = load_tables(DATA, "val")
    ids = sorted(tb["nodes_v2"].scenario_id.unique())[:4]
    t = {k: v[v.scenario_id.isin(ids)].reset_index(drop=True) for k, v in tb.items()}
    idx = t["nodes_v2"].sort_values(["scenario_id", "node_id"])[["scenario_id", "node_id"]].reset_index(drop=True)
    return t, idx


def _future_perturbed(t, day):
    t2 = {k: v.copy() for k, v in t.items()}
    s = t2["signals"]; s.loc[s.observation_time > day, "value"] *= 1000.0
    a = t2["alerts_v2"]; fut = a.observation_time > day
    a.loc[fut, "reported_category"] = "warning_letter"; a.loc[fut, "forecast_prob"] = 0.99; a.loc[fut, "status"] = "forecast"
    extra = a.head(20).copy(); extra["observation_time"] = day + 1; extra["ingestion_time"] = day + 1; extra["publication_time"] = day
    t2["alerts_v2"] = pd.concat([a, extra], ignore_index=True)
    return t2


# 1 + "deliberate perturbation" test
@pytest.mark.parametrize("day", [100, 377, 650])
def test_01_future_records_do_not_change_features(small, day):
    t, idx = small
    a = build_features(t, idx, [day]); b = build_features(_future_perturbed(t, day), idx, [day])
    pd.testing.assert_frame_equal(a, b)


# 2
def test_02_hidden_columns_cannot_enter(small):
    t, idx = small
    t2 = dict(t); t2["signals"] = t["signals"].assign(true_hint=1.0); t2["alerts_v2"] = t["alerts_v2"].assign(label_x=1)
    t2["nodes"] = t["nodes"].assign(true_capacity=0.5)
    F = build_features(t2, idx, [200])
    assert not any(is_hidden(c) for c in F.columns)
    assert not any(is_hidden(c) for c in feature_columns(F.assign(y7=0, y14=0, y30=0, y60=0, days_to_onset=-1, split="x")))
    # only declared headroom is read from the v1 nodes table
    assert not {"fg_stock_days", "api_stock_days", "base_reject"} & set(F.columns)


# 3
def test_03_future_onsets_cannot_enter(small):
    t, idx = small
    assert "events" not in STATIC_TABLES and "node_health" not in STATIC_TABLES
    t2 = dict(t); t2["events"] = pd.read_parquet(os.path.join(DATA, "val", "events.parquet"))
    pd.testing.assert_frame_equal(build_features(t, idx, [300]), build_features(t2, idx, [300]))


def _toy(n=4000, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({"a": r.normal(5, 2, n), "b": np.where(r.random(n) < 0.2, np.nan, r.normal(size=n)),
                      "tier": r.choice(["manufacturer", "api_supplier"], n), "region": r.choice(["IN", "CN", "EU"], n)})
    y = (r.random(n) < 1 / (1 + np.exp(-(X.a - 7)))).astype(int)
    return X, y


# 4
def test_04_normalisation_fitted_on_train_only():
    X, y = _toy(); cols = ["a", "b", "tier", "region"]
    m = tr.logistic(cols).fit(X[cols], y)
    sc = m.named_steps["pre"].named_transformers_["num"].named_steps["sc"]
    assert np.isclose(sc.mean_[0], X.a.mean())
    Xv, _ = _toy(seed=1); Xv["a"] += 100
    m.predict_proba(Xv[cols])
    assert np.isclose(sc.mean_[0], X.a.mean())                         # predicting on other data refits nothing


# 5
def test_05_encoders_fitted_on_train_only():
    X, y = _toy(); cols = ["a", "b", "tier", "region"]
    m = tr.logistic(cols).fit(X[cols], y)
    oh = m.named_steps["pre"].named_transformers_["cat"]
    Xv, _ = _toy(seed=1); Xv["region"] = "PR"                             # unseen category in evaluation data
    p = m.predict_proba(Xv[cols])[:, 1]
    assert set(oh.categories_[1]) == {"IN", "CN", "EU"} and np.isfinite(p).all()
    h = tr.hgb(cols, max_iter=20).fit(X[cols], y)
    enc = h.named_steps["pre"].named_transformers_["cat"]
    assert set(enc.categories_[1]) == {"IN", "CN", "EU"}


# 6
def test_06_calibration_uses_validation_only():
    r = np.random.default_rng(0)
    p = r.uniform(0, 0.2, 20000); y = (r.random(20000) < p * 1.5).astype(int); g = r.integers(0, 50, 20000)
    c, rep = cal.select(p, y, g)
    assert c.fitted_on == "val" and rep["chosen"] in cal.ORDER
    sel = os.path.join(ROOT, "results/v2/models/H30_selection.joblib")
    if os.path.exists(sel):
        import joblib
        s = joblib.load(sel)
        assert all(cc.fitted_on == "val" for cc in s["cals"].values())


# 7
def test_07_test_and_ood_never_used_in_selection():
    src = open(os.path.join(ROOT, "experiments/v2_p3_forecasting.py")).read()
    stage1 = src.split("# ======================================================================= stage 1")[1].split("# ---- save the Phase-4 interface")[0]
    assert not re.search(r"test|ood|EVAL_SPLITS", stage1), "stage 1 (training/selection) references test or OOD data"
    stage2_pos = src.index("stage 2: evaluate once")
    assert src.index("chosen = min(eligible") < stage2_pos                # selection happens before any evaluation


# 8
def test_08_no_node_day_in_train_and_test():
    f = os.path.join(ROOT, "cache/v2p3")
    if not os.path.exists(os.path.join(f, "train.parquet")):
        pytest.skip("tables not built")
    sets = {s: set(pd.read_parquet(os.path.join(f, f"{s}.parquet"), columns=["scenario_id"]).scenario_id) for s in
            ["train", "val", "test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not sets[names[i]] & sets[names[j]]


# 9
def test_09_embargo_rules():
    for H in (7, 14, 30, 60):
        before = np.where(embargo_mask(730, H, 365, "before"))[0]; after = np.where(embargo_mask(730, H, 365, "after"))[0]
        assert before.max() + H < 365 <= after.min()


# 10
def test_10_feature_construction_is_deterministic(small):
    t, idx = small
    pd.testing.assert_frame_equal(build_features(t, idx, DAYS[:20]), build_features(t, idx, DAYS[:20]))


# 11
def test_11_predictions_reproducible():
    X, y = _toy(); cols = ["a", "b", "tier", "region"]
    p1 = tr.proba(tr.fit(tr.hgb(cols, max_iter=50), X, y, cols), X, cols)
    p2 = tr.proba(tr.fit(tr.hgb(cols, max_iter=50), X, y, cols), X, cols)
    assert np.array_equal(p1, p2)


# 12 + 13 on saved predictions
def test_12_13_probabilities_valid_and_unique():
    f = os.path.join(ROOT, "results/v2/phase3_predictions/test.parquet")
    if not os.path.exists(f):
        pytest.skip("predictions not produced yet")
    p = pd.read_parquet(f)
    assert p.p_cal.between(0, 1).all() and p.p_raw.between(0, 1).all()
    assert not p.duplicated(["scenario_id", "node_id", "t", "horizon", "model"]).any()


def test_table_integrity_checks():
    f = os.path.join(ROOT, "cache/v2p3/test.parquet")
    if not os.path.exists(f):
        pytest.skip("tables not built")
    check_table(pd.read_parquet(f))


def test_forecaster_future_perturbation(small):
    d = os.path.join(ROOT, "results/v2/models/selected")
    if not os.path.exists(os.path.join(d, "forecaster.json")):
        pytest.skip("forecaster not saved yet")
    from mapsc.forecast.predict import RiskForecaster
    fc = RiskForecaster.load(d); t, idx = small
    a = fc.predict(t, 377, idx); b = fc.predict(_future_perturbed(t, 377), 377, idx)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.horizon) == {7, 14, 30, 60} and a.p_cal.between(0, 1).all()
