"""Evaluate E_aug (failure-trained single agent) on `test` under exactly the multiseed_eval.py scenarios; per-seed validation calibrator (raw vs Platt by the
same CV rule). Stores results/multiseed/eaug_seed{SEED}.joblib in the same format. NEVER touches holdout."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.forecasting import calibrate
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from sklearn.metrics import average_precision_score, roc_auc_score
SEED = int(os.environ.get("SEED", "0")); PRE = os.environ.get("PRE", ""); OUTSUB = os.environ.get("OUTSUB", "multiseed"); ONLY = os.environ.get("SCEN"); CALGEN = os.environ.get("CALGEN"); EVALGEN = os.environ.get("EVALGEN"); CACHE = A.CACHE.replace("tables", "")
log = lambda *a: print(time.strftime("%H:%M:%S"), "E_aug eval seed", SEED, *a, flush=True)
bundle = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib"))); sysm = bundle["sysm"]
ea = joblib.load(os.path.join(CACHE, f"{PRE}e_aug_seed{SEED}.joblib"))
def pred(X, avail):
    Xm = X if avail is None or avail.min() == 1 else SY.mask_columns(X, avail, sysm.groups)
    pr = ea["agent"].predict(Xm); ev = evidence_arrays(Xm, sysm.cols); out = {}
    for H in A.HORIZONS:
        mdl, thr = ea["meta"][H]; sf = dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **ev)
        out[H] = mdl.predict(SY.single_agent_features(sf, Xm, H, thr))
    return out
va, X = A.table("val", gen=CALGEN), A.table(os.environ.get("EVALSPLIT", "test"), gen=EVALGEN); cal = {}; pv = pred(va, None)
for H in A.HORIZONS:
    y = va[f"y{H}"].to_numpy(); mk = y >= 0; cal[H] = calibrate.choose(pv[H][mk], y[mk], va.scenario_id.to_numpy()[mk])[1]
log("calibrators; platt:", [H for H, c in cal.items() if c is not None])
ug, gi = np.unique(X.scenario_id.to_numpy(), return_inverse=True)
S = {"rand_q0.00": ("rand", 0.0), "rand_q0.25": ("rand", 0.25), "rand_q0.50": ("rand", 0.5), "rand_q0.75": ("rand", 0.75), "rowiid_q0.50": ("row", 0.5),
     "struct_external": ("down", ("weather", "logistics")), "struct_compliance": ("down", ("regulatory", "financial")), "struct_internal": ("down", ("operations", "network"))}
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS
S.update({f"single_{s}": ("down", (s,)) for s in SPECS})
if ONLY: S = {k: v for k, v in S.items() if k in ONLY.split(",")}
out = {}; t0 = time.time()
for name, (kind, arg) in S.items():
    av = SY.avail_matrix(X, arg, 5000 + SEED) if kind == "rand" else SY.avail_matrix_row(X, arg, 6000 + SEED) if kind == "row" else SY.avail_down(X, arg)
    P = pred(X, av)
    for H in A.HORIZONS:
        y = X[f"y{H}"].to_numpy(); mk = y >= 0; q = EM.clip(cal[H].predict(P[H]) if cal[H] else P[H])
        ll = EM.logloss_vec(y[mk], q[mk]); ssum = np.bincount(gi[mk], weights=ll, minlength=len(ug)); n = np.bincount(gi[mk], minlength=len(ug))
        out[(name, H, "E_aug")] = dict(ssum=ssum.astype(np.float64), n=n, auprc=float(average_precision_score(y[mk], q[mk])), auroc=float(roc_auc_score(y[mk], q[mk])),
                                       brier=float(np.mean((q[mk] - y[mk]) ** 2)), log_loss=float(ll.mean()))
    log("scenario", name, round(time.time() - t0), "s")
joblib.dump(dict(seed=SEED, nets=ug, res=out), os.path.join(A.PKG, "results", OUTSUB, f"eaug_seed{SEED}.joblib")); log("saved")
