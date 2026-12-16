"""Validation-only selection of each specialist's training-masking configuration (Arms S-fixed and S-random; rule frozen in RESEARCH_DECISIONS.md PB8h).
Reads cached candidates (train_candidates.py) + Plan A's clean specialists; scores them on the G2 VALIDATION split only.
    SEEDS=0,1 python -W ignore research/pharma_mas_forecasting/PLAN_B/training/select_configs.py"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
os.environ.setdefault("GEN", "g2")
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.PLAN_B.training import masking as K, specialists as SP
CACHE = A.CACHE.replace("tables", ""); PB = os.path.join(A.PKG, "PLAN_B"); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]; HS = (7, 14, 30, 60); B = 500
SCEN = {"complete": 0.0, "f25": 0.25, "f50": 0.5, "f75": 0.75}; GUARD_MEAN, GUARD_UB = 0.002, 0.004
log = lambda *a: print(time.strftime("%H:%M:%S"), "select", *a, flush=True)
def ece(p, y, bins=10):
    o = np.argsort(p); b = np.array_split(o, bins); return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in b) / len(p))
va = A.table("val"); cols = A.feature_cols(va); groups, _ = A.specialist_columns(cols); nets, inv = K.network_index(va); nn = len(nets); Y = {H: va[f"y{H}"].to_numpy() for H in HS}
SP_LIST = list(groups); rows = []; arr = {}                                   # arr[(seed, spec, cand, scen)] = (ssum[nn, H*view], n[nn, H*view])
for seed in SEEDS:
    bundle = joblib.load(os.path.join(CACHE, "g2_arch_bundle.joblib" if seed == 0 else f"g2_arch_bundle_seed{seed}.joblib")); cands = joblib.load(os.path.join(CACHE, f"planb_g2_cands_seed{seed}.joblib"))
    for si, s in enumerate(SP_LIST):
        c = groups[s]; models = {"clean": SP.from_plan_a(bundle["sysm"].agents[s])}; models.update({cid: r["agent"] for (sp, cid), r in cands.items() if sp == s})
        sub = va[["scenario_id"] + c]
        for sc, f in SCEN.items():
            Xs = sub if f == 0 else K.mask_table_for_spec(sub, c, f=f, seed=5000 + 100 * si + int(f * 100))[0]       # identical masks for every candidate and seed
            for cid, ag in models.items():
                pr = ag.predict(Xs); S = np.zeros((nn, len(HS) * 2)); N = np.zeros((nn, len(HS) * 2)); j = 0
                for H in HS:
                    mk = Y[H] >= 0
                    for view in ("basic", "deep"):
                        p = EM.clip(pr[(view, H)]); ll = EM.logloss_vec(Y[H][mk], p[mk]); S[:, j] = np.bincount(inv[mk], weights=ll, minlength=nn); N[:, j] = np.bincount(inv[mk], minlength=nn); j += 1
                        if view == "deep" and H == 30: au, ec = float(roc_auc_score(Y[H][mk], p[mk])), ece(p[mk], Y[H][mk].astype(float))
                rows.append(dict(seed=seed, spec=s, cand=cid, scenario=sc, loss=float((S.sum(0) / N.sum(0)).mean()), auroc_deep_H30=au, ece_deep_H30=ec)); arr[(seed, s, cid, sc)] = (S, N)
        log("seed", seed, s, "scored")
D = pd.DataFrame(rows); D.to_csv(os.path.join(PB, "results", "pilot", "selection_scenario_losses.csv"), index=False)
def loss_boot(S_N_list, idx):
    """mean over seeds of mean over (H,view) of row-weighted loss on the resampled networks"""
    return np.mean([(S[idx].sum(0) / N[idx].sum(0)).mean() for S, N in S_N_list])
rng = np.random.default_rng(0); IDX = [rng.integers(0, nn, nn) for _ in range(B)]; ALL = np.arange(nn)
ORDER = {"S-fixed": lambda cs: ["clean"] + sorted([x for x in cs if x.startswith("fixed_nh")], key=lambda z: int(z[8:])), "S-random": lambda cs: ["clean"] + [x for x in ("rand_R1", "rand_R2", "rand_R3") if x in cs]}
sel, report = {}, []
for arm in ("S-fixed", "S-random"):
    sel[arm] = {}
    for s in SP_LIST:
        allc = sorted({k[2] for k in arr if k[1] == s}); cl = ORDER[arm](allc)
        def J(idx, c): return np.mean([np.sort([ (arr[(sd, s, c, sc)][0][idx].sum(0) / arr[(sd, s, c, sc)][1][idx].sum(0)).mean() for sc in SCEN])[-2:].mean() for sd in SEEDS])
        def comp(idx, c): return np.mean([(arr[(sd, s, c, "complete")][0][idx].sum(0) / arr[(sd, s, c, "complete")][1][idx].sum(0)).mean() for sd in SEEDS])
        j0 = {c: J(ALL, c) for c in cl}; jb = {c: np.array([J(i, c) for i in IDX]) for c in cl}; cmp0 = {c: comp(ALL, c) - comp(ALL, "clean") for c in cl}; cmpb = {c: np.array([comp(i, c) - comp(i, "clean") for i in IDX]) for c in cl}
        elig = [c for c in cl if c == "clean" or (cmp0[c] <= GUARD_MEAN and np.percentile(cmpb[c], 97.5) <= GUARD_UB)]; best = min(elig, key=lambda c: j0[c]); se = {c: float((jb[c] - jb[best]).std()) for c in elig}
        within = [c for c in elig if j0[c] - j0[best] <= se[c]]; pick = [c for c in cl if c in within][0]                       # least masked within one SE of the best
        gain = j0["clean"] - j0[pick]; clear = (pick != "clean") and gain > float((jb["clean"] - jb[pick]).std())
        final = pick if clear else "clean"
        sel[arm][s] = dict(selected=final, best_by_J=best, least_masked_within_1SE=pick, clear_winner=bool(clear), J=j0, J_clean_minus_pick=float(gain), se_paired_clean_vs_pick=float((jb["clean"] - jb[pick]).std()) if pick != "clean" else None,
                           eligible=elig, complete_loss_diff_vs_clean=cmp0, seed_J={sd: float(np.sort([ (arr[(sd, s, final, sc)][0].sum(0) / arr[(sd, s, final, sc)][1].sum(0)).mean() for sc in SCEN])[-2:].mean()) for sd in SEEDS})
        report.append(dict(arm=arm, spec=s, selected=final, best_by_J=best, within_1SE_least_masked=pick, clear_winner=bool(clear), J_clean=j0["clean"], J_selected=j0[final], gain=j0["clean"] - j0[final], eligible=",".join(elig)))
        log(arm, s, "->", final, "(best", best, ", least within 1SE", pick, ", clear" if clear else ", no clear winner")
json.dump(sel, open(os.path.join(PB, "results", "pilot", "selection.json"), "w"), indent=1, default=float); pd.DataFrame(report).to_csv(os.path.join(PB, "results", "pilot", "selection_summary.csv"), index=False); print(pd.DataFrame(report).round(5).to_string())
