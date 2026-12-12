"""Final `test` forecasting evaluation (spec §18.9). Nothing is chosen on `test`.

Frozen from val: Phase 3; logistic / LightGBM settings (cache/benchmark/chosen_*.json); GRU hidden size and seeds;
the calibration method and fit (on val predictions, exactly as in bench_forecasting.py); the val warning thresholds.
Models are refitted on `train` with the chosen settings (no `test` data involved).

    BENCH_UNLOCK_TEST=final-2026-12-12 BENCH_SPLIT=test python experiments/bench_final_forecasting.py --stage sklearn|gru|report
Output: results/benchmark/test_forecasting.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.benchmarks import forecasting as F  # noqa: E402
from mapsc.benchmarks import stats as S  # noqa: E402
from mapsc.forecast import calibration as C  # noqa: E402
from mapsc.forecast.evaluate import full, lead_summary, lead_times  # noqa: E402
from mapsc.forecast.labels import HORIZONS  # noqa: E402

assert D.SPLIT == "test" and D.UNLOCK_TEST
VAL, TEST = D.CACHE_VAL, D.CACHE
PV, PT = os.path.join(VAL, "pred_{}.parquet"), os.path.join(TEST, "pred_{}.parquet")
KEY = ["scenario_id", "node_id", "t"]
os.makedirs(TEST, exist_ok=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def save(path, rows, p):
    out = rows[KEY].copy()
    for H in HORIZONS:
        out[f"p{H}"] = p[H]
    out.to_parquet(path, index=False)


def stage_sklearn():
    train, val, test = F.train_rows(), F.cached_rows("val"), F.cached_rows("test")
    cols = F.columns(train)
    log(f"train {train.shape} val {val.shape} test {test.shape}")
    check = {}
    for name, make in (("gbdt_lightgbm", F.gbdt_forecaster), ("logistic_l2", F.logistic_forecaster)):
        if os.path.exists(PT.format(name)):
            continue
        base = make()
        chosen = json.load(open(os.path.join(VAL, f"chosen_{name}.json")))
        m = F.SklearnForecaster(name, base.factories)
        for H in HORIZONS:                                           # only the configuration chosen on val, one horizon at a time
            m.models[H], m.chosen[H] = _fit_one(base, train, cols, H, chosen[str(H)]), chosen[str(H)]
            log(f"{name} H{H} fitted ({chosen[str(H)]})")
        m.cols = cols
        pv = m.predict_proba(val)
        cached = pd.read_parquet(PV.format(name))
        diff = max(float(np.abs(cached[f"p{H}"].to_numpy() - pv[H]).max()) for H in HORIZONS)
        log(f"{name}: refit vs cached val predictions, max abs difference {diff:.2e}")
        json.dump(dict(max_abs_diff_val=diff), open(os.path.join(TEST, f"refit_check_{name}.json"), "w"))
        save(PT.format(name), test, m.predict_proba(test))
    p3 = F.Phase3Forecaster()
    save(PT.format("phase3"), test, p3.predict_proba(test))


def _fit_one(base, train, cols, H, cfg):
    X = F._float32(train, cols)
    use = (train[f"y{H}"] >= 0).to_numpy()
    model = base.factories[cfg](cols)
    if "pre__cat__dtype" in model.get_params():
        model.set_params(pre__cat__dtype=np.float32)
    model.fit(X[use] if not use.all() else X, train[f"y{H}"].to_numpy()[use])
    return model


def stage_gru():
    import torch
    torch.set_num_threads(6)
    val = F.cached_rows("val")
    test = F.cached_rows("test")
    num = [c for c in F.columns(val) if c not in ("tier", "region")]
    F.build_store("test", num, log=log)
    seq = F.SeqData("test", test[KEY])
    hidden = json.load(open(os.path.join(D.OUT, "forecasting.json")))["gru_selected"]["hidden"]
    for s in (0, 1, 2):
        name = f"gru_h{hidden}_s{s}"
        if os.path.exists(PT.format(name)):
            continue
        m = F.GRUForecaster.load(os.path.join(VAL, f"{name}.pt"), hidden, s, seq)
        save(PT.format(name), test, m.predict_proba(seq))
        log(f"{name} done")


def stage_report():
    val = pd.read_parquet(os.path.join(D.ROOT, "cache", "v2p3", "val.parquet"), columns=KEY + [f"y{H}" for H in HORIZONS])
    test = pd.read_parquet(os.path.join(D.ROOT, "cache", "v2p3", "test.parquet"), columns=KEY + [f"y{H}" for H in HORIZONS])
    onsets = pd.read_parquet(os.path.join(D.ROOT, "cache", "v2p4", "test_onsets.parquet"))
    vj = json.load(open(os.path.join(D.OUT, "forecasting.json")))
    hidden = vj["gru_selected"]["hidden"]
    sources = {"phase3": ["phase3"], "logistic_l2": ["logistic_l2"], "gbdt_lightgbm": ["gbdt_lightgbm"],
               "gru": [f"gru_h{hidden}_s{s}" for s in (0, 1, 2)]}
    for names in sources.values():
        for n in names:
            assert (pd.read_parquet(PV.format(n), columns=KEY).to_numpy() == val[KEY].to_numpy()).all(), n
            assert (pd.read_parquet(PT.format(n), columns=KEY).to_numpy() == test[KEY].to_numpy()).all(), n
    out = dict(split=f"test (all {test.scenario_id.nunique()} networks); semi-held-out (used in Phase 3-7R development reports)",
               note="every model, calibrator, configuration and warning threshold frozen from val; nothing chosen on test",
               bootstrap="1000 resamples of whole networks, percentile intervals", gru_selected=vj["gru_selected"], horizons={})
    for H in HORIZONS:
        uv, ut = (val[f"y{H}"] >= 0).to_numpy(), (test[f"y{H}"] >= 0).to_numpy()
        yv, y = val[f"y{H}"].to_numpy()[uv].astype(int), test[f"y{H}"].to_numpy()[ut].astype(int)
        gv, groups = val.scenario_id.to_numpy()[uv], test.scenario_id.to_numpy()[ut]
        res, probs = {}, {}
        for m, names in sources.items():
            pv = np.mean([pd.read_parquet(PV.format(n), columns=[f"p{H}"])[f"p{H}"].to_numpy() for n in names], axis=0)
            p = np.mean([pd.read_parquet(PT.format(n), columns=[f"p{H}"])[f"p{H}"].to_numpy() for n in names], axis=0)
            vres = vj["horizons"][str(H)]["models"][m]
            if m != "phase3":
                cal, _ = C.select(pv[uv], yv, gv)                        # fitted on val only, as in the val report
                assert cal.method == vres["calibrator"], (m, H, cal.method, vres["calibrator"])
                p = cal.predict(p)
            q = p[ut]
            probs[m] = q
            r = full(y, q)
            if m != "phase3":
                r["calibrator"] = cal.method
            thr = float(vres["warning_threshold"])                       # val threshold, not re-selected
            alarm = q >= thr
            r["warning_threshold"] = thr
            r["warning_precision"] = float(y[alarm].mean()) if alarm.any() else None
            r["warning_recall"] = float(alarm[y == 1].mean())
            r["lead_time"] = lead_summary(lead_times(test[KEY], p, thr, onsets))
            r["alarm_rate"] = float(alarm.mean())
            res[m] = r
            del p, pv
            gc.collect()
        point, ci, paired = S.cluster_bootstrap_metrics(groups, y, probs, "phase3")
        for m in res:
            for k, v in point[m].items():
                assert abs(v - res[m][k]) < 1e-6, (H, m, k, v, res[m][k])
            res[m]["ci"] = ci[m]
        out["horizons"][str(H)] = dict(models=res, paired=paired)
        log(f"H{H} " + " ".join(f"{m}: auprc {res[m]['auprc']:.3f} ll {res[m]['log_loss']:.4f}" for m in res))
        del probs, point
        gc.collect()
    h30 = out["horizons"]["30"]["paired"]
    out["primary_holm_H30"] = S.holm({f"{k}|{met}": v[met]["p_boot"] for k, v in h30.items() for met in ("log_loss", "auprc")})
    json.dump(out, open(os.path.join(D.OUT, "test_forecasting.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sklearn", "gru", "report"])
    dict(sklearn=stage_sklearn, gru=stage_gru, report=stage_report)[ap.parse_args().stage]()
