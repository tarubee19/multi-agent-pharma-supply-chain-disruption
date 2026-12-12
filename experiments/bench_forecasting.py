"""Forecasting comparison on val (spec §6): Phase 3 vs L2 logistic, LightGBM and GRU; H7/H14/H30/H60.

Fit on train, choose configurations and calibrators on val, report on val (optimistic for every model, Phase 3
included). Stages can be run separately; predictions are cached in cache/benchmark.

    python experiments/bench_forecasting.py --stage sklearn
    python experiments/bench_forecasting.py --stage gru
    python experiments/bench_forecasting.py --stage report
Output: results/benchmark/forecasting.json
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

PRED = os.path.join(D.CACHE, "pred_{}.parquet")


def save_pred(name, val, p):
    out = val[["scenario_id", "node_id", "t"]].copy()
    for H in HORIZONS:
        out[f"p{H}"] = p[H]
    out.to_parquet(PRED.format(name), index=False)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stage_sklearn():
    val = F.cached_rows("val")
    train = F.train_rows()
    cols = F.columns(train)
    log(f"train {train.shape} val {val.shape}")
    for make in (F.gbdt_forecaster, F.logistic_forecaster):
        m = make()
        if os.path.exists(PRED.format(m.name)):
            continue
        m.fit(train, val, cols, log=log)
        save_pred(m.name, val, m.predict_proba(val))
        json.dump({str(k): v for k, v in m.chosen.items()}, open(os.path.join(D.CACHE, f"chosen_{m.name}.json"), "w"))
    p3 = F.Phase3Forecaster()
    save_pred(p3.name, val, p3.predict_proba(val))


def stage_gru():
    import torch
    torch.set_num_threads(6)
    val = F.cached_rows("val")
    train = F.train_rows()
    num = [c for c in F.columns(train) if c not in ("tier", "region")]
    ycols = [f"y{H}" for H in HORIZONS]
    ytr, yva = train[ycols].to_numpy(np.int8), val[ycols].to_numpy(np.int8)
    keys = ["scenario_id", "node_id", "t"]
    for split in ("val", "train"):
        F.build_store(split, num, log=log)
    tr, va = F.SeqData("train", train[keys]), F.SeqData("val", val[keys])
    scaler = F.GRUForecaster.fit_scaler(tr, np.arange(len(train)))
    base = np.array([(ytr[:, j] == 1).sum() / (ytr[:, j] >= 0).sum() for j in range(4)])
    del train
    info = {}
    for hidden in (32, 64):
        for seed in (0, 1, 2):
            m = F.GRUForecaster(hidden, seed)
            if os.path.exists(PRED.format(m.name)):
                continue
            t0 = time.time()
            m.fit(tr, ytr, va, yva, scaler, base, log=log)
            save_pred(m.name, val, m.predict_proba(va))
            torch.save(dict(state=m.net.state_dict(), scaler=scaler), os.path.join(D.CACHE, f"{m.name}.pt"))
            info[m.name] = dict(val_log_loss=m.val_log_loss, seconds=time.time() - t0)
            json.dump(info[m.name], open(os.path.join(D.CACHE, f"info_{m.name}.json"), "w"))


MODELS = ("phase3", "logistic_l2", "gbdt_lightgbm")
KEY = ["scenario_id", "node_id", "t"]


def stage_report():
    """One horizon at a time, reading only the columns that horizon needs."""
    val = pd.read_parquet(os.path.join(D.ROOT, "cache", "v2p3", f"{D.check_split('val')}.parquet"),
                          columns=KEY + [f"y{H}" for H in HORIZONS])
    onsets = pd.read_parquet(os.path.join(D.ROOT, "cache", "v2p4", "val_onsets.parquet"))
    out = dict(split="val (all 400 networks)", note="configuration and calibrator selection on the same split: optimistic",
               bootstrap="1000 resamples of whole networks, percentile intervals", horizons={})
    # GRU: hidden size chosen by mean val log loss over seeds; the 3 seeds of that size are averaged
    gru = {}
    for h in (32, 64):
        names = [f"gru_h{h}_s{s}" for s in (0, 1, 2) if os.path.exists(PRED.format(f"gru_h{h}_s{s}"))]
        if names:
            gru[h] = (np.mean([json.load(open(os.path.join(D.CACHE, f"info_{n}.json")))["val_log_loss"] for n in names]), names)
    sources = {m: [m] for m in MODELS if os.path.exists(PRED.format(m))}
    if gru:
        h = min(gru, key=lambda k: gru[k][0])
        sources["gru"] = gru[h][1]
        out["gru_selected"] = dict(hidden=h, seeds=len(gru[h][1]),
                                   val_log_loss_by_hidden={str(k): float(v[0]) for k, v in gru.items()})
    for names in sources.values():
        for n in names:
            assert (pd.read_parquet(PRED.format(n), columns=KEY).to_numpy() == val[KEY].to_numpy()).all(), n
    for H in HORIZONS:
        use = (val[f"y{H}"] >= 0).to_numpy()
        y = val[f"y{H}"].to_numpy()[use].astype(int)
        groups = val.scenario_id.to_numpy()[use]
        res, probs = {}, {}
        for m, names in sources.items():
            p = np.mean([pd.read_parquet(PRED.format(n), columns=[f"p{H}"])[f"p{H}"].to_numpy() for n in names], axis=0)
            if m != "phase3":                                          # Phase 3 output is already calibrated
                cal, _ = C.select(p[use], y, groups)
                p = cal.predict(p)
            q = p[use]
            probs[m] = q
            r = full(y, q)
            if m != "phase3":
                r["calibrator"] = cal.method
            # warning threshold: top 5 % of eligible val node-days
            thr = float(np.quantile(q, 0.95))
            alarm = q >= thr
            r["warning_threshold"] = thr
            r["warning_precision"] = float(y[alarm].mean()) if alarm.any() else None
            r["warning_recall"] = float(alarm[y == 1].mean())
            r["lead_time"] = lead_summary(lead_times(val[KEY], p, thr, onsets))
            r["alarm_rate"] = float(alarm.mean())
            res[m] = r
            del p
            gc.collect()
        point, ci, paired = S.cluster_bootstrap_metrics(groups, y, probs, "phase3")
        for m in res:
            for k, v in point[m].items():                              # same definitions as mapsc.forecast.evaluate
                assert abs(v - res[m][k]) < 1e-6, (H, m, k, v, res[m][k])
            res[m]["ci"] = ci[m]
        out["horizons"][str(H)] = dict(models=res, paired=paired)
        log(f"H{H} " + " ".join(f"{m}: auprc {res[m]['auprc']:.3f} ll {res[m]['log_loss']:.4f}" for m in res))
        del use, y, groups, probs, point
        gc.collect()
    h30 = out["horizons"]["30"]["paired"]
    out["primary_holm_H30"] = S.holm({f"{k}|{met}": v[met]["p_boot"] for k, v in h30.items() for met in ("log_loss", "auprc")})
    for m in ("logistic_l2", "gbdt_lightgbm"):
        f = os.path.join(D.CACHE, f"chosen_{m}.json")
        if os.path.exists(f):
            out[f"chosen_{m}"] = json.load(open(f))
    os.makedirs(D.OUT, exist_ok=True)
    json.dump(out, open(os.path.join(D.OUT, "forecasting.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sklearn", "gru", "report"])
    dict(sklearn=stage_sklearn, gru=stage_gru, report=stage_report)[ap.parse_args().stage]()
