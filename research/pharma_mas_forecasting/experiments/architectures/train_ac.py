"""Coordinator-evidence experiment (docs/PREREGISTRATION_COORD_EVIDENCE.md). Trains, per horizon, two failure-trained centralised GBMs that receive the
coordinator's aggregated specialist evidence in addition to the raw features. No agent is refitted (OOF specialist outputs come from the existing bundle).
    SEED=0 python .../train_ac.py            (GEN=g2 PRE=g2_ for the second generator; SMOKE=1 quick)"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.coordination.coordinator import Coordinator, SPECS, FUNCS
from research.pharma_mas_forecasting.src.forecasting import learners
CACHE = A.CACHE.replace("tables", ""); SEED = int(os.environ.get("SEED", "0")); PRE = os.environ.get("PRE", ""); AUG_Q = (0.0, 0.2, 0.4); SMOKE = bool(os.environ.get("SMOKE"))
log = lambda *a: print(time.strftime("%H:%M:%S"), "AC seed", SEED, *a, flush=True)
def numeric(cf): return [k for k, v in cf.items() if not k.startswith("_") and isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind in "fiub"]
def frame(cf, names): return np.column_stack([cf[n] for n in names]).astype(np.float32)
def c3_names(cf): return [f"lp_{s}" for s in SPECS] + [f"avail_{s}" for s in SPECS]
def coord_sets(sysm, b, H, find, av, X):
    full = Coordinator(budget=b, funcs=FUNCS); full.thr = sysm.thr; c3 = Coordinator(budget=6, funcs=("followup",)); c3.thr = sysm.thr
    return full.coordinate(H, find, av, X), c3.coordinate(H, find, av, X)
if __name__ == "__main__":
    bundle = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib"))); sysm = bundle["sysm"]
    tr = A.table("train", days=np.arange(6, 730, 14))
    Ytr = SY.labels(tr); out = dict(models={}, names={}, budget={}); t0 = time.time()
    for H in ((30,) if SMOKE else A.HORIZONS):
        b = bundle["choice"][H]["budget"]; ftr = sysm.findings(tr, H=H, oof=sysm.oof); full_rows, logit_rows, ys = [], [], []
        for k, q in enumerate(AUG_Q):
            av = SY.avail_matrix(tr, q, 100 + k + 1000 * SEED); Xm = SY.mask_columns(tr, av, sysm.groups); raw = A.to_matrix(Xm, sysm.cols)
            cf_full, cf_c3 = coord_sets(sysm, b, H, ftr, av, tr)
            if k == 0: nm_full = numeric(cf_full); nm_c3 = c3_names(cf_c3)
            full_rows.append(np.hstack([raw, frame(cf_full, nm_full)])); logit_rows.append(np.hstack([raw, frame(cf_c3, nm_c3)])); ys.append(Ytr[H])
        y = np.concatenate(ys); m = y >= 0; Mf, Ml = np.vstack(full_rows), np.vstack(logit_rows); del full_rows, logit_rows
        out["models"][(H, "AC_full")] = learners.LGBM(seed=SEED).fit(Mf[m], y[m]); out["models"][(H, "AC_logit")] = learners.LGBM(seed=SEED).fit(Ml[m], y[m])
        out["names"][H] = dict(full=nm_full, c3=nm_c3); out["budget"][H] = b; del Mf, Ml; log("H", H, "trained", round(time.time() - t0), "s", "budget", b, "n_full_coord_feats", len(nm_full))
    joblib.dump(out, os.path.join(CACHE, PRE + f"ac_seed{SEED}{'_smoke' if SMOKE else ''}.joblib")); log("saved")
