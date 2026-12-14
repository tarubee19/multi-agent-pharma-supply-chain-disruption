"""Multi-seed validation + missing-information study (Tasks 2 & 3). For one training seed: load its bundle, fit validation calibrators
(raw vs Platt by CV; fixed per seed), evaluate on `test` under availability scenarios, store per-network log-loss sums (for two-way bootstrap over
networks x seeds) and global metrics. NEVER touches holdout_iid.
Scenarios: random persistent per-network failures at availability 100/75/50/25% (q=0,.25,.5,.75); transient row-iid failures q=.5;
structured failures: external feeds down (weather+logistics), compliance feeds down (regulatory+financial), internal data down (operations+network),
and each single specialist down.
    SEED=1 python .../multiseed_eval.py
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.forecasting import calibrate
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from sklearn.metrics import average_precision_score, roc_auc_score
SEED = int(os.environ.get("SEED", "0")); PRE = os.environ.get("PRE", ""); OUTSUB = os.environ.get("OUTSUB", "multiseed"); ONLY = os.environ.get("SCEN"); CALGEN = os.environ.get("CALGEN"); EVALGEN = os.environ.get("EVALGEN"); CACHE = A.CACHE.replace("tables", "")
log = lambda *a: print(time.strftime("%H:%M:%S"), "seed", SEED, *a, flush=True)
WHICH = ("A", "C", "D", "E"); WHICH_LIGHT = ("A", "C", "D")
bundle = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib")))
va, X = A.table("val", gen=CALGEN), A.table(os.environ.get("EVALSPLIT", "test"), gen=EVALGEN); cva, cx = INF.Cache(bundle, va), INF.Cache(bundle, X)
cal = {}
for H in A.HORIZONS:
    v = INF.variants(bundle, va, H, cache=cva, which=WHICH); y = va[f"y{H}"].to_numpy(); mk = y >= 0
    for k, p in v.items():
        cal[(H, k)] = calibrate.choose(p[mk], y[mk], va.scenario_id.to_numpy()[mk])[1]
log("calibrators fitted; platt used for:", sorted({k for (h, k), c in cal.items() if c is not None}))
sc_ids = X.scenario_id.to_numpy(); ug, gi = np.unique(sc_ids, return_inverse=True)
S = {"rand_q0.00": ("rand", 0.0), "rand_q0.25": ("rand", 0.25), "rand_q0.50": ("rand", 0.5), "rand_q0.75": ("rand", 0.75), "rowiid_q0.50": ("row", 0.5),
     "struct_external": ("down", ("weather", "logistics")), "struct_compliance": ("down", ("regulatory", "financial")), "struct_internal": ("down", ("operations", "network"))}
S.update({f"single_{s}": ("down", (s,)) for s in SY.SPECS})
if ONLY: S = {k: v for k, v in S.items() if k in ONLY.split(",")}
out = {}; t0 = time.time()
for name, (kind, arg) in S.items():
    av = SY.avail_matrix(X, arg, 5000 + SEED) if kind == "rand" else SY.avail_matrix_row(X, arg, 6000 + SEED) if kind == "row" else SY.avail_down(X, arg)
    for H in A.HORIZONS:
        which = WHICH_LIGHT if name.startswith("single_") else WHICH
        v = INF.variants(bundle, X, H, avail=av, cache=cx, key=name, which=which); y = X[f"y{H}"].to_numpy(); mk = y >= 0
        for k, p in v.items():
            cc = cal[(H, k)]; q = cc.predict(p) if cc else p; q = EM.clip(q)
            ll = EM.logloss_vec(y[mk], q[mk]); ssum = np.bincount(gi[mk], weights=ll, minlength=len(ug)); n = np.bincount(gi[mk], minlength=len(ug))
            out[(name, H, k)] = dict(ssum=ssum.astype(np.float64), n=n, auprc=float(average_precision_score(y[mk], q[mk])), auroc=float(roc_auc_score(y[mk], q[mk])),
                                     brier=float(np.mean((q[mk] - y[mk]) ** 2)), log_loss=float(ll.mean()))
    log("scenario", name, round(time.time() - t0), "s")
joblib.dump(dict(seed=SEED, nets=ug, res=out), os.path.join(A.PKG, "results", OUTSUB, f"seed{SEED}.joblib"))
log("saved")
