"""Evaluate the coordinator-evidence variants (AC_logit, AC_full) exactly like multiseed_eval.py (same scenarios, availability draws 5000+SEED, validation calibration rule,
per-network log-loss sums), writing results/<OUTSUB>/ac_seed{SEED}.joblib. Env: SEED, PRE (g2_), GEN (g2), EVALSPLIT (test|confirm2), OUTSUB."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.forecasting import calibrate
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.experiments.architectures.train_ac import coord_sets, frame
from sklearn.metrics import average_precision_score, roc_auc_score
SEED = int(os.environ.get("SEED", "0")); PRE = os.environ.get("PRE", ""); OUTSUB = os.environ.get("OUTSUB", "ac"); SPLIT = os.environ.get("EVALSPLIT", "test"); CACHE = A.CACHE.replace("tables", ""); GEN = os.environ.get("GEN")
log = lambda *a: print(time.strftime("%H:%M:%S"), "AC eval seed", SEED, *a, flush=True)
bundle = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib"))); sysm = bundle["sysm"]; ac = joblib.load(os.path.join(CACHE, PRE + f"ac_seed{SEED}.joblib"))
va, X = A.table("val", gen=GEN), A.table(SPLIT, gen=GEN); cva, cx = INF.Cache(bundle, va), INF.Cache(bundle, X)
def predict(Xs, cache, avail, H):
    Xm = Xs if avail.min() == 1 else SY.mask_columns(Xs, avail, sysm.groups); raw = A.to_matrix(Xm, sysm.cols); f = sysm.findings(Xs, H=H, pred=cache.spec)
    cf_full, cf_c3 = coord_sets(sysm, ac["budget"][H], H, f, avail, Xs); nm = ac["names"][H]
    return {"AC_full": ac["models"][(H, "AC_full")].predict(np.hstack([raw, frame(cf_full, nm["full"])])), "AC_logit": ac["models"][(H, "AC_logit")].predict(np.hstack([raw, frame(cf_c3, nm["c3"])]))}
cal = {}; one = np.ones((len(va), 6), np.float32)
for H in A.HORIZONS:
    v = predict(va, cva, one, H); y = va[f"y{H}"].to_numpy(); mk = y >= 0
    for k, p in v.items(): cal[(H, k)] = calibrate.choose(p[mk], y[mk], va.scenario_id.to_numpy()[mk])[1]
log("calibrated")
ug, gi = np.unique(X.scenario_id.to_numpy(), return_inverse=True); out = {}; t0 = time.time()
for name, q in {"rand_q0.00": 0.0, "rand_q0.25": 0.25, "rand_q0.50": 0.5, "rand_q0.75": 0.75}.items():
    av = SY.avail_matrix(X, q, 5000 + SEED)
    for H in A.HORIZONS:
        v = predict(X, cx, av, H); y = X[f"y{H}"].to_numpy(); mk = y >= 0
        for k, p in v.items():
            cc = cal[(H, k)]; qq = EM.clip(cc.predict(p) if cc else p); ll = EM.logloss_vec(y[mk], qq[mk])
            out[(name, H, k)] = dict(ssum=np.bincount(gi[mk], weights=ll, minlength=len(ug)).astype(np.float64), n=np.bincount(gi[mk], minlength=len(ug)), auprc=float(average_precision_score(y[mk], qq[mk])),
                                     auroc=float(roc_auc_score(y[mk], qq[mk])), brier=float(np.mean((qq[mk] - y[mk]) ** 2)), log_loss=float(ll.mean()), p=qq[mk].astype(np.float32), y=y[mk].astype(np.int8) if name in ("rand_q0.00", "rand_q0.50") and H == 30 else None)
    log("scenario", name, round(time.time() - t0), "s")
os.makedirs(os.path.join(A.PKG, "results", OUTSUB), exist_ok=True); joblib.dump(dict(seed=SEED, nets=ug, res={k: {a: b for a, b in d.items() if not (a in ("p", "y") and not (k[0] in ("rand_q0.00", "rand_q0.50") and k[1] == 30))} for k, d in out.items()}), os.path.join(A.PKG, "results", OUTSUB, f"ac_seed{SEED}.joblib")); log("saved")
