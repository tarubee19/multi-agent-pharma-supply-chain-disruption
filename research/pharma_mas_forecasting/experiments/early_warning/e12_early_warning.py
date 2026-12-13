"""E12 early warning at a fixed alert budget. Thresholds = top-5% of VALIDATION scores of each model/horizon (frozen); applied to test.
Event = disruption onset (onset_day >= 66); warned = >=1 alert on an eligible weekly day in [onset-60, onset-1]. The H=60 model is used for the
60-day window (also reports H=30 on a 30-day window). Ground-truth onsets are used for EVALUATION only.
    python research/pharma_mas_forecasting/experiments/early_warning/e12_early_warning.py [split]
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from mapsc.forecast.labels import build_node_labels
CACHE = A.CACHE.replace("tables", ""); SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
root = A.HOLDOUT_ROOT if SPLIT.startswith("holdout") else A.DATA_ROOT
X = A.table(SPLIT); onsets = build_node_labels(root, SPLIT)["onsets"]
S = joblib.load(os.path.join(CACHE, "arch_preds.joblib")); P, thr = S["preds"], S["thr"]
rows = []
for H in (30, 60):
    for k in ("A", "D", "E_single_agent", "C3_gbm", "C1_mean"):
        p = P[(SPLIT, H, k)]; mk = ~np.isnan(p)
        r = EM.early_warning(X[mk].reset_index(drop=True), p[mk], thr[(H, k)], onsets, lookback=H)
        r.update(split=SPLIT, H=H, model=k, thr=float(thr[(H, k)])); rows.append(r)
d = pd.DataFrame(rows); out = os.path.join(A.PKG, "results", "early_warning", f"e12_{SPLIT}.csv"); d.to_csv(out, index=False)
print(d.round(4).to_string(index=False))
