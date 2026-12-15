"""Event-level early warning for the FAILURE-AWARE models (A_aug, E_aug, D, AC_full) at availability 100% and 50%, G1 TEST (reused split), seeds given by SEEDS.
Alert threshold = top-5% of VALIDATION scores of each model under the SAME availability regime (matched alert rate; no test data in thresholds). Event = onset with onset_day >= H+6;
warned = >=1 alert on an eligible row (node not already disrupted: y_H >= 0) in [onset-H, onset-1]; lead = onset - first such alert. Alerts during an ongoing disruption cannot occur
because rows of already-disrupted nodes are excluded from the task (y_H = -1). Raw probabilities (no calibration; ranking at a fixed alert rate is calibration-free).
    SEEDS=0,1,2 python .../e12b_failure_aware.py   ->  results/early_warning/e12b_events.csv (one row per onset x model x seed x regime), e12b_alerts.csv"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.experiments.architectures.train_ac import coord_sets, frame
from mapsc.forecast.labels import build_node_labels
CACHE = A.CACHE.replace("tables", ""); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]; HS = (7, 14, 30, 60); ALERT = 0.05
log = lambda *a: print(time.strftime("%H:%M:%S"), "ew", *a, flush=True)
va, X = A.table("val"), A.table("test"); onsets = build_node_labels(A.DATA_ROOT, "test")["onsets"]; ev_rows, al_rows = [], []
for SEED in SEEDS:
    bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib")); sysm = bundle["sysm"]; ac = joblib.load(os.path.join(CACHE, f"ac_seed{SEED}.joblib"))
    ea = joblib.load(os.path.join(CACHE, f"e_aug_seed{SEED}.joblib")); cva, cx = INF.Cache(bundle, va), INF.Cache(bundle, X)
    def ea_p(Xm, H):
        pr = ea["agent"].predict(Xm); mdl, th = ea["meta"][H]; return mdl.predict(SY.single_agent_features(dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **evidence_arrays(Xm, sysm.cols)), Xm, H, th))
    def preds(Xs, cache, av, H, key):
        v = INF.variants(bundle, Xs, H, avail=av, cache=cache, key=key, which=("A", "D")); Xm = Xs if av.min() == 1 else SY.mask_columns(Xs, av, sysm.groups)
        f = sysm.findings(Xs, H=H, pred=cache.spec); cf, _ = coord_sets(sysm, ac["budget"][H], H, f, av, Xs)
        return {"A_aug": v["A_aug"], "D": v["D"], "E_aug": ea_p(Xm, H), "AC_full": ac["models"][(H, "AC_full")].predict(np.hstack([A.to_matrix(Xm, sysm.cols), frame(cf, ac["names"][H]["full"])]))}
    for q in (0.0, 0.5):
        av_v, av_t = SY.avail_matrix(va, q, 5000 + SEED), SY.avail_matrix(X, q, 5000 + SEED)
        for H in HS:
            pv, pt = preds(va, cva, av_v, H, f"v{q}"), preds(X, cx, av_t, H, f"t{q}"); yv, yt = va[f"y{H}"].to_numpy(), X[f"y{H}"].to_numpy(); mk = yt >= 0
            for k in pt:
                thr = EM.budget_threshold(pv[k][yv >= 0]) if ALERT == 0.05 else np.nan; p = pt[k][mk]; d = X.loc[mk, ["scenario_id", "node_id", "t", "days_to_onset"]].reset_index(drop=True); d["warn"] = p >= thr
                w = d[d.warn]; tp = ((w.days_to_onset > 0) & (w.days_to_onset <= H)).to_numpy(); nm = len(d) * 7.0 / 30.0
                al_rows.append(dict(seed=SEED, avail=int(round((1 - q) * 100)), H=H, model=k, thr=float(thr), n_rows=len(d), n_alerts=len(w), precision=float(tp.mean()) if len(w) else np.nan, false_alerts_per_supplier_month=float((~tp).sum() / nm), alert_rate=float(d.warn.mean())))
                alerts = {g: np.sort(gg.t.to_numpy()) for g, gg in w.groupby(["scenario_id", "node_id"])}
                for o in onsets.itertuples():
                    if o.onset_day < H + 6: continue
                    ts = alerts.get((o.scenario_id, o.node_id), np.array([])); m = ts[(ts >= o.onset_day - H) & (ts <= o.onset_day - 1)]
                    ev_rows.append(dict(seed=SEED, avail=int(round((1 - q) * 100)), H=H, model=k, scenario_id=o.scenario_id, node_id=o.node_id, onset_day=o.onset_day, type=o.event_type, warned=int(len(m) > 0), lead=float(o.onset_day - m.min()) if len(m) else np.nan))
        log("seed", SEED, "q", q, "done")
os.makedirs(os.path.join(A.PKG, "results", "early_warning"), exist_ok=True)
pd.DataFrame(ev_rows).to_csv(os.path.join(A.PKG, "results", "early_warning", "e12b_events.csv"), index=False); pd.DataFrame(al_rows).to_csv(os.path.join(A.PKG, "results", "early_warning", "e12b_alerts.csv"), index=False); log("saved")
