"""Fault-localisation follow-up (see docs/PREREGISTRATION_FAULT_LOCALISATION_2.md): native diagnostics for A_aug/E_aug, D ablation, predictions saved.
Identical corruption streams to fault_localisation.py. SEED=0 python .../fault_localisation2.py (SMOKE=1 quick)."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS, logit
SEED = int(os.environ.get("SEED", "0")); SMOKE = bool(os.environ.get("SMOKE")); CACHE = A.CACHE.replace("tables", ""); H = 30
log = lambda *a: print(time.strftime("%H:%M:%S"), "fault2 seed", SEED, *a, flush=True)
bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib")); sysm = bundle["sysm"]
ea = joblib.load(os.path.join(CACHE, f"e_aug_seed{SEED}.joblib"))
va, X = A.table("val"), A.table("test")
if SMOKE: X = X[X.scenario_id.isin(np.unique(X.scenario_id)[:40])].reset_index(drop=True); va = va[va.scenario_id.isin(np.unique(va.scenario_id)[:40])].reset_index(drop=True)
CONT = lambda c: c not in ("tier", "region") and not c.endswith(("__never", "__age", "__n30", "__n90", "__n180", "__n_open", "__revisions", "__cancelled30")) and not c.startswith("net_")
ccols = {s: [c for c in sysm.groups[s] if CONT(c)] for s in SPECS}; allnum = [c for s in SPECS for c in ccols[s]]
sd_val = va[allnum].std().replace(0, 1); med_val = va[allnum].median()
grp = {c: s for s, cs in sysm.groups.items() for c in cs}
def gindex(cols):
    names = A.matrix_names(cols); return np.array([SPECS.index(grp["tier"] if nm == "tier_api" else grp["region"] if nm.startswith("region_") else grp[nm]) for nm in names])
A_boost = bundle["aug_model"][H].m; A_g = gindex(sysm.cols)
E_view = ea["agent"].views["deep"]; E_boost = [m.m for m in ea["agent"].models[("deep", H)]]; E_g = gindex(E_view)
def group_shap(boosters, Mx, g):
    c = np.mean([b.predict(Mx, pred_contrib=True)[:, :-1] for b in boosters], 0); return np.stack([c[:, g == j].sum(1) for j in range(6)], 1)
def ea_p(Xm):
    pr = ea["agent"].predict(Xm); ev = evidence_arrays(Xm, sysm.cols); mdl, th = ea["meta"][H]
    return mdl.predict(SY.single_agent_features(dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **ev), Xm, H, th))
def dis(M): return np.stack([np.abs(M[:, j] - np.nanmean(np.delete(M, j, 1), 1)) for j in range(6)], 1)
def raw_stats(Xs, cache, tag, T):
    n = len(Xs); out = {}; t = time.time()
    f = sysm.findings(Xs, H=H, pred=cache.spec); L = logit(f["deep"]); out["D_disagree"] = dis(L); out["D_own"] = np.abs(np.nan_to_num(L)); T["D_disagree"] = time.time() - t
    t = time.time(); Mx = A.to_matrix(Xs, sysm.cols); S = group_shap([A_boost], Mx, A_g); T["A_aug_shap"] = time.time() - t; out["A_aug_shap_abs"] = np.abs(S); out["A_aug_shap_dis"] = dis(S)
    t = time.time(); Me = A.to_matrix(Xs, E_view); S = group_shap(E_boost, Me, E_g); T["E_aug_shap"] = time.time() - t; out["E_aug_shap_abs"] = np.abs(S); out["E_aug_shap_dis"] = dis(S)
    t = time.time(); full = INF.variants(bundle, Xs, H, cache=cache, key=tag, which=("A", "D")); pe = ea_p(Xs); T["plain_forward_A_D_E"] = time.time() - t
    P = {"A_aug": full["A_aug"], "D": full["D"], "E_aug": pe}; ref = {k: logit(v) for k, v in P.items()}; occ = {k: np.zeros((n, 6)) for k in P}; t = time.time()
    for j in range(6):
        av = np.ones((n, 6), np.float32); av[:, j] = 0
        v = INF.variants(bundle, Xs, H, avail=av, cache=cache, key=f"{tag}_d{j}", which=("A", "D")); pm = ea_p(SY.mask_columns(Xs, av, sysm.groups))
        for k, p in (("A_aug", v["A_aug"]), ("D", v["D"]), ("E_aug", pm)): occ[k][:, j] = np.abs(ref[k] - logit(p))
    for k in P: out[k + "_occl"] = occ[k]
    T["occl_all"] = time.time() - t
    z = np.stack([np.nanmean(np.abs((Xs[ccols[s]].to_numpy(np.float64) - med_val[ccols[s]].to_numpy()) / sd_val[ccols[s]].to_numpy()), 1) for s in SPECS], 1)
    out["input_only"] = np.nan_to_num(z, nan=0.0); return out
def net_agg(R, gi, nn): return {k: np.stack([np.bincount(gi, weights=np.nan_to_num(v[:, j]), minlength=nn) / np.maximum(np.bincount(gi, minlength=nn), 1) for j in range(6)], 1) for k, v in R.items()}
t0 = time.time(); cv = INF.Cache(bundle, va); gv_u, gv = np.unique(va.scenario_id.to_numpy(), return_inverse=True)
Nv = net_agg(raw_stats(va, cv, "val", {}), gv, len(gv_u)); MU = {k: v.mean(0) for k, v in Nv.items()}; SD = {k: v.std(0) + 1e-9 for k, v in Nv.items()}; log("val reference done")
nets, gi = np.unique(X.scenario_id.to_numpy(), return_inverse=True); nn = len(nets); rows = []
def corrupt(mech, feed_of_net, rng):          # identical to fault_localisation.py
    Xc = X.copy()
    for j, s in enumerate(SPECS):
        sel = np.where(feed_of_net[gi] == j)[0]
        if len(sel) == 0: continue
        cols = [c for c in sysm.groups[s] if c not in ("tier", "region")] if mech == "shuffle" else ccols[s]
        if mech == "shuffle":
            src = sel[rng.permutation(len(sel))]
            for c in cols: v = Xc[c].to_numpy(copy=True); v[sel] = X[c].to_numpy()[src]; Xc[c] = v
        else:
            for c in cols:
                v = X[c].to_numpy(np.float64, copy=True); ok = ~np.isnan(v[sel]); r = sel[ok]
                v[r] = v[r] + rng.normal(0, 2.0 * sd_val[c], len(r)) if mech == "noise" else med_val[c]; Xc[c] = v.astype(np.float32)
    return Xc
for mi, mech in enumerate(("shuffle", "noise", "stuck")):
    rng = np.random.default_rng(7000 + 100 * SEED + mi); feed = rng.integers(0, 6, nn)
    Xc = corrupt(mech, feed, rng); t = time.time(); cc = INF.Cache(bundle, Xc); tc = time.time() - t; T = {"specialist_pass": tc}
    N = net_agg(raw_stats(Xc, cc, f"c_{mech}", T), gi, nn); log(mech, {k: round(v, 1) for k, v in T.items()})
    for k, v in N.items():
        Z = np.abs((v - MU[k]) / SD[k]); rk = np.argsort(-Z, 1)
        for i in range(nn): rows.append(dict(seed=SEED, mech=mech, method=k, net=nets[i], truth=int(feed[i]), pred=int(rk[i, 0]), top1=int(rk[i, 0] == feed[i]), top2=int(feed[i] in rk[i, :2])))
    for k, sec in T.items(): rows.append(dict(seed=SEED, mech=mech, method="_timing_" + k, net="-", truth=-1, pred=-1, top1=np.nan, top2=np.nan, seconds=sec, nrows=len(Xc)))
pd.DataFrame(rows).to_csv(os.path.join(A.PKG, "results", "faultloc", f"v2_seed{SEED}{'_smoke' if SMOKE else ''}.csv"), index=False); log("saved", round(time.time() - t0), "s")
