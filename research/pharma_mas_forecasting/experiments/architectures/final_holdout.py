"""FINAL HOLDOUT (evaluate once; design frozen). Uses the frozen bundle, validation-fitted calibrators and thresholds; nothing is refitted.
Produces results/architectures/holdout_metrics.csv, results/statistical_analysis/paired_holdout.csv, results/early_warning/e12_holdout.csv,
results/robustness/e7_holdout.csv.   python research/pharma_mas_forecasting/experiments/architectures/final_holdout.py"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from mapsc.forecast.labels import build_node_labels
CACHE = A.CACHE.replace("tables", ""); R = A.PKG + "/results"
bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib")); S = joblib.load(os.path.join(CACHE, "arch_preds.joblib")); cal, thr = S["cal"], S["thr"]
X = A.table("holdout_iid"); c = INF.Cache(bundle, X); rows, preds, e7 = [], {}, []
def cp(H, k, p):
    p = np.nan_to_num(p, nan=0.03) if k.startswith("B_") else p; cc = cal[(H, k)]; return cc.predict(p) if cc else p
for H in A.HORIZONS:
    y = X[f"y{H}"].to_numpy(); mk = y >= 0
    v = INF.variants(bundle, X, H, cache=c, which=("A", "A_aug", "B", "C", "D", "E"))
    for k, p in v.items():
        q = cp(H, k, p); preds[(H, k)] = np.where(mk, q, np.nan)
        r = EM.forecast_metrics(y[mk], q[mk], thr[(H, k)]); r.update(split="holdout_iid", H=H, model=k); rows.append(r)
    av = SY.avail_matrix(X, 0.5, 1000)
    v5 = INF.variants(bundle, X, H, avail=av, cache=c, key="q.5", which=("A", "A_aug", "C", "D", "E"))
    for k, p in v5.items():
        q = cp(H, k, p); preds[(H, k, "q.5")] = np.where(mk, q, np.nan)
        r = EM.forecast_metrics(y[mk], q[mk]); r.update(split="holdout_iid", H=H, model=k, q=0.5); e7.append(r)
pd.DataFrame(rows).to_csv(R + "/architectures/holdout_metrics.csv", index=False); pd.DataFrame(e7).to_csv(R + "/robustness/e7_holdout.csv", index=False)
st = []
for H in A.HORIZONS:
    y = X[f"y{H}"].to_numpy(); mk = y >= 0; pb = EM.PairedBoot(X.scenario_id.to_numpy()[mk], y[mk], B=1000, B_rank=100, seed=H)
    for a, b, tag in (("D", "A", None), ("D", "C3_gbm", None), ("D", "E_single_agent", None), ("D", "A_aug", None), ("E_single_agent", "A", None),
                      ("D", "A", "q.5"), ("D", "A_aug", "q.5"), ("D", "E_single_agent", "q.5"), ("A_aug", "A", "q.5")):
        ka, kb = ((H, a, tag), (H, b, tag)) if tag else ((H, a), (H, b))
        for m, vv in pb.compare(preds[ka][mk], preds[kb][mk], kinds=("log_loss", "brier", "auprc")).items():
            st.append(dict(split="holdout_iid", H=H, a=a, b=b, availability=tag or "full", metric=m, **vv))
pd.DataFrame(st).to_csv(R + "/statistical_analysis/paired_holdout.csv", index=False)
on = build_node_labels(A.HOLDOUT_ROOT, "holdout_iid")["onsets"]; ew = []
for H in (30, 60):
    for k in ("A", "D", "E_single_agent", "C3_gbm"):
        p = preds[(H, k)]; mk = ~np.isnan(p)
        r = EM.early_warning(X[mk].reset_index(drop=True), p[mk], thr[(H, k)], on, lookback=H); r.update(H=H, model=k); ew.append(r)
pd.DataFrame(ew).to_csv(R + "/early_warning/e12_holdout.csv", index=False)
print(pd.DataFrame(rows).pivot(index="model", columns="H", values="log_loss").round(4).to_string())
