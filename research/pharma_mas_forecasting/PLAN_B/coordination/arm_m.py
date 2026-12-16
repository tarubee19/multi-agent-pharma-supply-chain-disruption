"""ARM M (meta-layer, per-specialist feed-outage probability). Specialists are Plan A's clean specialists, unchanged. NOT specialist-level failure-aware training.
Candidate p_j in {0,.25,.5,.75}: probability that specialist j is down in the augmented meta-training copy (one clean copy + one augmented copy; others at reference .25);
coordinate search; objective = mean of the two largest validation scenario log losses over {availability 100/75/50/25, single-feed outage of j}, H-averaged raw probabilities;
least p within one paired-bootstrap SE of the best; if the gain over the reference p=.25 is below one SE keep the reference. Validation only.
    SEEDS=0,1 python -W ignore research/pharma_mas_forecasting/PLAN_B/coordination/arm_m.py"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
os.environ.setdefault("GEN", "g2")
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.PLAN_B.coordination import build_team as BT
from research.pharma_mas_forecasting.PLAN_B.evaluation import val_scenarios as VS
CACHE = A.CACHE.replace("tables", ""); PB = os.path.join(A.PKG, "PLAN_B"); SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]; GRID = (0.0, 0.25, 0.5, 0.75); REF = 0.25; B = 500
log = lambda *a: print(time.strftime("%H:%M:%S"), "armM", *a, flush=True)
tr = A.table("train", days=np.arange(6, 730, 14)); va = A.table("val"); Ytr = SY.labels(tr); nets, inv = np.unique(va.scenario_id.to_numpy(), return_inverse=True); nn = len(nets); Yva = {H: va[f"y{H}"].to_numpy() for H in BT.HS}
def scen_losses(team, preds, seed, groups):
    """per scenario: (ssum[nn,4], n[nn,4]) raw-probability log loss per horizon"""
    out = {}
    names = list(VS.AVAIL) + [f"single_{s}" for s in SPECS]
    for nm in names:
        av = VS.availability(va, nm, seed) if nm in VS.AVAIL else SY.avail_down(va, (nm[7:],)); S = np.zeros((nn, 4)); N = np.zeros((nn, 4)); Xm = SY.mask_columns(va, av, groups)   # coordinator sees the masked table, as in Plan A inference
        for k, H in enumerate(BT.HS):
            mk = Yva[H] >= 0; p = EM.clip(team.predict(Xm, av, H, preds)); ll = EM.logloss_vec(Yva[H][mk], p[mk]); S[:, k] = np.bincount(inv[mk], weights=ll, minlength=nn); N[:, k] = np.bincount(inv[mk], minlength=nn)
        out[nm] = (S, N)
    return out
res, sel = {}, {}
for seed in SEEDS:
    bundle = joblib.load(os.path.join(CACHE, "g2_arch_bundle.joblib" if seed == 0 else f"g2_arch_bundle_seed{seed}.joblib")); sysm = bundle["sysm"]; agents = sysm.agents; bud = {H: bundle["choice"][H]["budget"] for H in BT.HS}
    preds = {s: agents[s].predict(va) for s in SPECS}
    for j, sj in enumerate(SPECS):
        for p in GRID:
            if (p == REF and j > 0): res[(seed, sj, p)] = res[(seed, SPECS[0], p)]; continue          # reference team is the same for every specialist
            vec = np.full(6, REF); vec[j] = p; t0 = time.time()
            team = BT.fit_team(f"M_{sj}_{p}", agents, sysm.oof, tr, Ytr, bud, seed, avail_sets=BT.avail_copies(tr, seed, per_spec_p=[np.zeros(6), vec]))
            res[(seed, sj, p)] = scen_losses(team, preds, seed, sysm.groups); log("seed", seed, sj, "p", p, round(time.time() - t0), "s")
    # final team: pick below, refit and save
rng = np.random.default_rng(0); IDX = [rng.integers(0, nn, nn) for _ in range(B)]; ALL = np.arange(nn); rows = []
for j, sj in enumerate(SPECS):
    scs = list(VS.AVAIL) + [f"single_{sj}"]
    def J(idx, p): return np.mean([np.sort([(res[(sd, sj, p)][sc][0][idx].sum(0) / res[(sd, sj, p)][sc][1][idx].sum(0)).mean() for sc in scs])[-2:].mean() for sd in SEEDS])
    j0 = {p: J(ALL, p) for p in GRID}; jb = {p: np.array([J(i, p) for i in IDX]) for p in GRID}; best = min(GRID, key=lambda p: j0[p]); se = {p: float((jb[p] - jb[best]).std()) for p in GRID}
    within = [p for p in GRID if j0[p] - j0[best] <= se[p]]; pick = min(within); gain = j0[REF] - j0[pick]; clear = pick != REF and gain > float((jb[REF] - jb[pick]).std()); final = pick if clear else REF
    sel[sj] = dict(selected_p=final, best=best, least_p_within_1SE=pick, clear_winner=bool(clear), J=j0, gain_vs_reference=float(gain)); rows.append(dict(spec=sj, selected_p=final, best_p=best, within_1SE_least=pick, clear=bool(clear), **{f"J_p{p}": j0[p] for p in GRID}))
    log(sj, "->", final, "best", best, "clear" if clear else "no clear winner")
json.dump(sel, open(os.path.join(PB, "results", "pilot", "armM_selection.json"), "w"), indent=1, default=float); pd.DataFrame(rows).to_csv(os.path.join(PB, "results", "pilot", "armM_selection.csv"), index=False); print(pd.DataFrame(rows).round(5).to_string())
# refit the selected team per seed and cache
for seed in SEEDS:
    bundle = joblib.load(os.path.join(CACHE, "g2_arch_bundle.joblib" if seed == 0 else f"g2_arch_bundle_seed{seed}.joblib")); sysm = bundle["sysm"]; bud = {H: bundle["choice"][H]["budget"] for H in BT.HS}
    vec = np.array([sel[s]["selected_p"] for s in SPECS]); team = BT.fit_team("M_selected", sysm.agents, sysm.oof, tr, Ytr, bud, seed, avail_sets=BT.avail_copies(tr, seed, per_spec_p=[np.zeros(6), vec]))
    joblib.dump(dict(team=team, p=vec), os.path.join(CACHE, f"planb_g2_armM_team_seed{seed}.joblib")); log("saved team seed", seed, vec)
