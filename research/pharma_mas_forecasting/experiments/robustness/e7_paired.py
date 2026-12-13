"""Paired network-level tests for E7 (seed-0 availability pattern, saved predictions): D vs A_aug, D vs A, A_aug vs A, D vs D_clean_trained."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
CACHE = A.CACHE.replace("tables", ""); X = A.table("test"); rows = []
for q in (0.25, 0.5):
    for H in A.HORIZONS:
        P = joblib.load(os.path.join(CACHE, f"e7_preds_q{q}_H{H}.joblib")); y = X[f"y{H}"].to_numpy(); mk = y >= 0
        pb = EM.PairedBoot(X.scenario_id.to_numpy()[mk], y[mk], B=1000, B_rank=200, seed=H)
        for a, b in (("D", "A_aug"), ("D", "A"), ("A_aug", "A"), ("D", "D_clean_trained"), ("D", "C3_gbm"), ("D", "E_single_agent")):
            for m, v in pb.compare(P[a][mk].astype(float), P[b][mk].astype(float), kinds=("log_loss", "auprc")).items():
                rows.append(dict(q=q, H=H, a=a, b=b, metric=m, **v))
out = os.path.join(A.PKG, "results", "statistical_analysis", "e7_paired.csv"); pd.DataFrame(rows).to_csv(out, index=False)
d = pd.DataFrame(rows); print(d[d.metric == "log_loss"][["q", "H", "a", "b", "diff", "ci_low", "ci_high"]].round(5).to_string(index=False))
