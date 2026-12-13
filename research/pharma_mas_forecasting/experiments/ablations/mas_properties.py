"""Task 3 (Phase 3): non-accuracy properties of the multi-agent decomposition -- evidence provenance, information coverage, failure isolation.
Seed-0 bundle, TEST split only (holdout untouched). Everything here is an analysis of already-trained systems; nothing is tuned.
P1 provenance fidelity : for alerted (top-5% of val scores) rows with a true onset within H=30, which specialist does each architecture credit?
   D: native, specialist with the largest deep-logit lift over its validation median; A / A_aug: post-hoc TreeSHAP summed over each specialist's columns.
   Agreement with a DOCUMENTED reference map (event type -> specialist whose feed carries that event's leading signals; an assumption, see docs).
P2 deletion faithfulness: removing the credited specialist should lower the score more than removing a random other available specialist
   (paired, network-cluster bootstrap CI); same test for D, A, A_aug (masking = what each system would see if the feed were lost).
P3 coverage/corroboration: share of alerts supported by >=2 independent specialist feeds (their own thresholds), and precision of corroborated vs single-source alerts.
P4 isolation: (a) damage when ONE feed is lost and flagged (from results/multiseed single_* scenarios, all seeds); (b) damage when ONE feed is silently
   corrupted (values permuted across rows, availability flag stays 1), raw probabilities, seed 0.
    python research/pharma_mas_forecasting/experiments/ablations/mas_properties.py
"""
import os, sys, json, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS, logit
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from mapsc.forecast.labels import build_node_labels
SEED = int(os.environ.get("SEED", "0")); SUF = "" if SEED == 0 else f"_seed{SEED}"; CACHE = A.CACHE.replace("tables", ""); H = 30; OUT = os.path.join(A.PKG, "results", "ablations"); R = {}
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib")); sysm = bundle["sysm"]
va, X = A.table("val"), A.table("test"); cv, cx = INF.Cache(bundle, va), INF.Cache(bundle, X)
REF = {"natural_disaster": "weather", "logistics_disruption": "logistics", "quality_failure": "operations", "regulatory_action": "regulatory",
       "discontinuation": "financial", "api_shortage": "network"}
# --- event type of the upcoming onset for each test row
on = build_node_labels(A.DATA_ROOT, "test")["onsets"]; typ = {(s, n, d): t for s, n, d, t in zip(on.scenario_id, on.node_id, on.onset_day, on.event_type)}
X["otype"] = [typ.get((s, n, t + int(dd))) if dd > 0 else None for s, n, t, dd in zip(X.scenario_id, X.node_id, X.t, X.days_to_onset)]
y = X[f"y{H}"].to_numpy()
# --- full-information scores on val (alert thresholds) and test
pv = INF.variants(bundle, va, H, cache=cv, which=("A", "D")); pt = INF.variants(bundle, X, H, cache=cx, which=("A", "D"))
SC = {"D": "D", "A": "A", "A_aug": "A_aug"}; thr = {k: EM.budget_threshold(pv[v][va[f"y{H}"].to_numpy() >= 0]) for k, v in SC.items()}
# --- attributions
Mx = A.to_matrix(X, sysm.cols); names = A.matrix_names(sysm.cols)
grp = {c: s for s, cs in sysm.groups.items() for c in cs}
gidx = np.array([SPECS.index(grp["tier"] if nm == "tier_api" else grp["region"] if nm.startswith("region_") else grp[nm]) for nm in names])
def shap_group(model):
    c = model.m.predict(Mx, pred_contrib=True)[:, :-1]
    return np.stack([c[:, gidx == j].sum(1) for j in range(len(SPECS))], 1)
f_va = sysm.findings(va, H=H, pred=cv.spec); f_te = sysm.findings(X, H=H, pred=cx.spec)
med = np.nanmedian(logit(f_va["deep"]), 0); lift_D = logit(f_te["deep"]) - med
attr = {"D": np.nan_to_num(lift_D, nan=-9), "A": shap_group(bundle["aug_model"][(H, "plain")]), "A_aug": shap_group(bundle["aug_model"][H])}
p_full = {"D": pt["D"], "A": pt["A"], "A_aug": INF.variants(bundle, X, H, cache=cx, which=("A",))["A_aug"]}
hit = {k: (p_full[k] > thr[k]) & (y == 1) & X.otype.isin(REF).to_numpy() for k in SC}
# --- deletion passes (each specialist's feed removed): used for P2 and for the architecture-neutral occlusion attribution
logp = {k: {} for k in SC}
for j, s_ in enumerate(SPECS):
    av = np.ones((len(X), len(SPECS)), np.float32); av[:, j] = 0
    v = INF.variants(bundle, X, H, avail=av, cache=cx, key=f"del_{s_}", which=("A", "D"))
    for k in SC: logp[k][j] = logit(v[SC[k]])
occ = {k: np.stack([logit(p_full[k]) - logp[k][j] for j in range(len(SPECS))], 1) for k in SC}      # logit drop when feed j is removed
ug, gi = np.unique(X.scenario_id.to_numpy(), return_inverse=True); rng = np.random.default_rng(0)
common = hit["D"] & hit["A"] & hit["A_aug"]
def boot_mean(v, rows, B=500):
    g = gi[rows]; sums = np.bincount(g, weights=v, minlength=len(ug)); cnt = np.bincount(g, minlength=len(ug)); idx = rng.integers(0, len(ug), (B, len(ug)))
    bs = sums[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1); return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
# --- P1: agreement of the credited specialist with the documented reference map.
#  definition 'native'    : D = specialist-logit lift over validation median; A/A_aug = grouped TreeSHAP (NOT equivalent across architectures)
#  definition 'occlusion' : credited = feed whose removal lowers the architecture's own score most (IDENTICAL definition for all architectures)
#  row sets: 'own' (rows each architecture alerts on) and 'common' (rows alerted by all three; paired comparison)
rows = []; agree = {}
for dfn, AT in (("native", attr), ("occlusion", occ)):
    for rs, hh in (("own", hit), ("common", {k: common for k in SC})):
        for k in SC:
            m = np.where(hh[k])[0]; top = AT[k][m].argmax(1); ref = np.array([SPECS.index(REF[t]) for t in X.otype.to_numpy()[m]]); ok = (top == ref).astype(float)
            mu, lo, hi = boot_mean(ok, m); agree[(dfn, rs, k)] = (m, ok)
            rows.append(dict(definition=dfn, rowset=rs, arch=k, n=len(m), top1_agrees=mu, lo=lo, hi=hi))
        if rs == "common":
            for a_, b_ in (("D", "A"), ("D", "A_aug")):
                m, oa = agree[(dfn, rs, a_)]; _, ob = agree[(dfn, rs, b_)]; mu, lo, hi = boot_mean(oa - ob, m)
                rows.append(dict(definition=dfn, rowset="common_paired", arch=f"{a_}-{b_}", n=len(m), top1_agrees=mu, lo=lo, hi=hi))
for k in SC:                                                                   # per event type (occlusion, own rows)
    m = np.where(hit[k])[0]; top = occ[k][m].argmax(1); ot = X.otype.to_numpy()[m]; ref = np.array([SPECS.index(REF[t]) for t in ot])
    for t in sorted(set(ot)):
        mm = ot == t; rows.append(dict(definition="occlusion", rowset=f"type:{t}", arch=k, n=int(mm.sum()), top1_agrees=float((top[mm] == ref[mm]).mean()), lo=np.nan, hi=np.nan))
P1 = pd.DataFrame(rows); P1.to_csv(os.path.join(OUT, f"mas_p1_provenance{SUF}.csv"), index=False); log("P1\n", P1[~P1.rowset.str.startswith("type")].round(3).to_string())
# --- P2 deletion faithfulness (native attribution; common rows): credited feed's removal vs a random other feed's removal
rows = []
for rs, hh in (("own", hit), ("common", {k: common for k in SC})):
    for k in SC:
        m = np.where(hh[k])[0]; top = attr[k][m].argmax(1)
        d_top = np.array([occ[k][i, t] for i, t in zip(m, top)])
        d_rnd = np.array([np.mean([occ[k][i, j] for j in range(len(SPECS)) if j != t]) for i, t in zip(m, top)])
        mu, lo, hi = boot_mean(d_top - d_rnd, m)
        rows.append(dict(rowset=rs, arch=k, n=len(m), drop_top=float(d_top.mean()), drop_random_other=float(d_rnd.mean()), diff=mu, lo=lo, hi=hi, frac_top_gt_random=float((d_top > d_rnd).mean())))
P2 = pd.DataFrame(rows); P2.to_csv(os.path.join(OUT, f"mas_p2_deletion_faithfulness{SUF}.csv"), index=False); log("P2\n", P2.round(3).to_string())
# --- P3 corroboration (D's coordinator evidence; independent feeds above their own thresholds)
tt = sysm.thr[H]; above = np.stack([logit(f_te["basic"][:, j]) > tt[s] for j, s in enumerate(SPECS)], 1); k_sup = above.sum(1)
al = p_full["D"] > thr["D"]; rows = []
for lo, hi, nm in ((0, 0, "0 feeds"), (1, 1, "1 feed"), (2, 6, ">=2 feeds")):
    m = al & (k_sup >= lo) & (k_sup <= hi); rows.append(dict(alerts_supported_by=nm, n_alerts=int(m.sum()), share_of_alerts=float(m.sum() / al.sum()), precision=float(y[m & (y >= 0)].mean()) if (m & (y >= 0)).any() else np.nan))
P3 = pd.DataFrame(rows); P3.to_csv(os.path.join(OUT, f"mas_p3_corroboration{SUF}.csv"), index=False); log("P3\n", P3.round(3))
# --- P4b silent corruption of one feed (flag stays 'available'); E_aug if present
ea = joblib.load(os.path.join(CACHE, f"e_aug_seed{SEED}.joblib")) if os.path.exists(os.path.join(CACHE, f"e_aug_seed{SEED}.joblib")) else None
def ea_pred(Xm, Hh):
    pr = ea["agent"].predict(Xm); mdl, th = ea["meta"][Hh]; sf = dict(basic=pr[("basic", Hh)], deep=pr[("deep", Hh)], **evidence_arrays(Xm, sysm.cols))
    return mdl.predict(SY.single_agent_features(sf, Xm, Hh, th))
def ll_all(Xm, key, cache):
    v = INF.variants(bundle, Xm, H, cache=cache, key=key, which=("A", "C", "D", "E"))
    if ea is not None: v["E_aug"] = ea_pred(Xm, H)
    mk = y >= 0; return {k: float(EM.logloss_vec(y[mk], EM.clip(p[mk])).mean()) for k, p in v.items() if k in ("A", "A_aug", "C3_gbm", "D", "E_single_agent", "E_aug")}
base = ll_all(X, "clean", cx); rows = [dict(corrupted="none", **base)]
for j, s in enumerate(SPECS):
    Xc = X.copy(); perm = np.random.default_rng(100 + j).permutation(len(X))
    for c in sysm.groups[s]: Xc[c] = X[c].to_numpy()[perm]
    r = ll_all(Xc, f"corrupt_{s}", INF.Cache(bundle, Xc)); rows.append(dict(corrupted=s, **{k: r[k] for k in r})); log("corrupt", s)
P4 = pd.DataFrame(rows); P4.to_csv(os.path.join(OUT, f"mas_p4b_silent_corruption{SUF}.csv"), index=False); log("P4b\n", P4.round(5))
log("done")
