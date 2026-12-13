"""E1. Conventional (centralised, no agents) ML comparison.
Hypothesis: a gradient-boosted/linear/temporal model on all 150 as-of features is a strong baseline; GBMs ~ LR (Phase 3).
Data: train (fit), val (calibration/selection), test + OOD splits (report). Seeds: model seed 0 (E1 point estimates);
multi-seed variability reported in e1_seeds. Metrics: AUROC, AUPRC, Brier, log loss, ECE, P/R/F1 at val-fixed 5% alert budget.
    python research/pharma_mas_forecasting/experiments/baselines/e1_centralised.py [splits...]
"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.forecasting import learners, calibrate, temporal
from research.pharma_mas_forecasting.src.evaluation import metrics as EM

OUT = os.path.join(A.PKG, "results", "baselines"); os.makedirs(OUT, exist_ok=True)
MODELS = ("lr", "rf", "xgb", "lgbm", "gru")
EVAL = sys.argv[1:] or ["test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

tr, va = A.table("train", days=np.arange(6, 730, 14)), A.table("val")
cols = A.feature_cols(tr); Mtr, Mva = A.to_matrix(tr, cols), A.to_matrix(va, cols)
num_cols = [c for c in cols if c not in ("tier", "region") and any(t in c for t in ("__last", "__z", "__age", "__n30", "ext_"))]
Str, mu, sd = temporal.build_sequences(tr, num_cols); Sva, _, _ = temporal.build_sequences(va, num_cols, mu=mu, sd=sd)
evals = {s: A.table(s) for s in EVAL}
Mev = {s: A.to_matrix(x, cols) for s, x in evals.items()}
Sev = {s: temporal.build_sequences(x, num_cols, mu=mu, sd=sd)[0] for s, x in evals.items()}
preds = {}; summary = []
for H in A.HORIZONS:
    ytr, yva = tr[f"y{H}"].to_numpy(), va[f"y{H}"].to_numpy(); mt, mv = ytr >= 0, yva >= 0
    for name in MODELS:
        t0 = time.time()
        if name == "gru":
            m = temporal.GRU(seed=0).fit(Str[mt], ytr[mt].astype(np.float32), Sva[mv], yva[mv].astype(np.float32))
            pv, pe = m.predict(Sva), {s: m.predict(Sev[s]) for s in EVAL}
        else:
            m = learners.make(name, seed=0).fit(Mtr[mt], ytr[mt]); pv, pe = m.predict(Mva), {s: m.predict(Mev[s]) for s in EVAL}
        cname, cal, cv = calibrate.choose(pv[mv], yva[mv], va.scenario_id.to_numpy()[mv])
        thr = EM.budget_threshold(cal.predict(pv[mv]) if cal else pv[mv], 0.05)
        for s in ["val"] + EVAL:
            p = pv if s == "val" else pe[s]; p = cal.predict(p) if cal else p
            d = va if s == "val" else evals[s]; y = d[f"y{H}"].to_numpy(); mk = y >= 0
            preds[(name, H, s)] = np.where(mk, p, np.nan).astype(np.float32)
            r = EM.forecast_metrics(y[mk], p[mk], thr); r.update(model=name, H=H, split=s, calibration=cname)
            summary.append(r)
        log("H", H, name, cname, "val logloss", round(cv["raw"], 5), round(time.time() - t0), "s")
pd.DataFrame(summary).to_csv(os.path.join(OUT, "e1_metrics.csv"), index=False)
joblib.dump({k: v for k, v in preds.items()}, os.path.join(A.PKG, "data", "cache", "e1_preds.joblib"))
log("done")
