"""E2-E5 (+E11 ablations, +follow-up budget curve): evaluate all architectures on val/test/OOD with fixed calibration.
Hypotheses and acceptance criteria: see docs/experimental_protocol.md. Reads the bundle written by train_arch.py.
    python research/pharma_mas_forecasting/experiments/architectures/e2_e5_evaluate.py [splits...]
"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF
from research.pharma_mas_forecasting.src.forecasting import calibrate
from research.pharma_mas_forecasting.src.evaluation import metrics as EM

CACHE = A.CACHE.replace("tables", ""); OUT = os.path.join(A.PKG, "results", "architectures"); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
SPLITS = sys.argv[1:] or ["test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]

def main():
    bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib"))
    va = A.table("val"); cva = INF.Cache(bundle, va)
    cal, thr, vp = {}, {}, {}
    for H in A.HORIZONS:
        v = INF.variants(bundle, va, H, cache=cva); y = va[f"y{H}"].to_numpy(); mk = y >= 0
        for k, p in v.items():
            if k.startswith("B_"):
                p = np.nan_to_num(p, nan=np.nanmean(p))
            c, cc, _ = calibrate.choose(p[mk], y[mk], va.scenario_id.to_numpy()[mk])
            cal[(H, k)] = cc; q = cc.predict(p[mk]) if cc else p[mk]; thr[(H, k)] = EM.budget_threshold(q, 0.05)
        log("val calibrators H", H)
    rows, preds = [], {}
    for s in ["val"] + SPLITS:
        X = va if s == "val" else A.table(s); c = cva if s == "val" else INF.Cache(bundle, X)
        for H in A.HORIZONS:
            v = INF.variants(bundle, X, H, cache=c); y = X[f"y{H}"].to_numpy(); mk = y >= 0
            for k, p in v.items():
                if k.startswith("B_"):
                    p = np.nan_to_num(p, nan=0.03)
                cc = cal[(H, k)]; p = cc.predict(p) if cc else p
                preds[(s, H, k)] = np.where(mk, p, np.nan).astype(np.float32)
                r = EM.forecast_metrics(y[mk], p[mk], thr[(H, k)]); r.update(split=s, H=H, model=k); rows.append(r)
            log(s, "H", H, "done")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "arch_metrics.csv"), index=False)
    joblib.dump(dict(preds=preds, cal=cal, thr=thr), os.path.join(CACHE, "arch_preds.joblib"))
    log("saved")

if __name__ == "__main__":
    main()
