"""PLAN B teams: restricted team search (validation only) and scoring of every team + Plan A / matched centralised baselines.
  PHASE=val   : fit the <=12-per-arm team combinations per seed, score on G2 VALIDATION under feed-outage and within-feed-degradation scenarios (compound outages are NOT scored
                for selection), apply the frozen team-selection rule, write results/pilot/team_selection.json and the fitted meta-models. Never opens planb_pilot.
  PHASE=pilot : load the frozen configs, score ALL teams + baselines on planb_pilot (all scenarios incl. compound outages). Does not select anything.
Team rule (frozen before PHASE=val): J(team)=mean of the two largest scenario losses (mean over horizons, raw probabilities) over the 7 val scenarios {avail100/75/50/25, deg25/50/75},
mean over seeds; least-masked team within one paired-bootstrap SE of the best; if its gain over the clean team is below one SE the clean team is kept ('no clear winner').
Scenario seeds: val 5000+SEED (feed outages), 5500+SEED (degradation); pilot 5000+SEED / 9000+SEED.  SEEDS=0,1 PHASE=val|pilot python -W ignore .../team_compare.py"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
os.environ.setdefault("GEN", "g2")
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.PLAN_B.coordination import build_team as BT
from research.pharma_mas_forecasting.PLAN_B.evaluation import val_scenarios as VS
from research.pharma_mas_forecasting.PLAN_B.training import masking as K, specialists as SP
CACHE = A.CACHE.replace("tables", ""); PB = os.path.join(A.PKG, "PLAN_B"); RES = os.path.join(PB, "results", "pilot"); PHASE_ = os.environ.get("PHASE", "val"); OUT = os.path.join(PB, "results", "confirmation") if PHASE_ == "confirm" else RES; SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]; PHASE = os.environ.get("PHASE", "val"); B = 500; HS = BT.HS; TAG = "" if PHASE != "confirm" else "_seeds" + "_".join(str(x) for x in SEEDS)
log = lambda *a: print(time.strftime("%H:%M:%S"), "team", PHASE, *a, flush=True)
DEG = {"deg25": 0.25, "deg50": 0.5, "deg75": 0.75}; SEL_SCEN = list(VS.AVAIL) + list(DEG); ALL_SCEN = SEL_SCEN + list(VS.COMPOUND)
def scen_input(X, name, seed, groups, dseed):
    """(table seen by coordinator/centralised models, availability matrix, kind)"""
    if name in DEG: return VS.degrade_all(X, groups, DEG[name], dseed + seed), np.ones((len(X), 6), np.float32), "deg"
    av = VS.availability(X, name, seed); return (X if av.min() == 1 else SY.mask_columns(X, av, groups)), av, "avail"
def cid_for(spec, cols, f):                      # fixed candidate matching masking level f for this specialist (same n_hide realisation rule as training)
    return "clean" if f == 0 else f"fixed_nh{K.n_hide(f, len(K.units(cols)))}"
def team_defs(sel, groups):
    """<=12 per arm. returns {name: ({spec: cid}, arm)}; duplicate configurations are merged by name key."""
    fx = {s: sel["S-fixed"][s]["selected"] for s in SPECS}; rd = {s: sel["S-random"][s]["selected"] for s in SPECS}; T = {}
    T["clean"] = ({s: "clean" for s in SPECS}, "ref")
    for f in (0.25, 0.5, 0.75): T[f"fixed_common_f{int(f*100)}"] = ({s: cid_for(s, groups[s], f) for s in SPECS}, "S-fixed")
    T["fixed_individual"] = (fx, "S-fixed")
    for s in SPECS:
        sw = dict(fx); sw[s] = "clean"
        if sw != fx and all(sw != v[0] for v in T.values()): T[f"fixed_individual_minus_{s}"] = (sw, "S-fixed")
    for r in ("rand_R1", "rand_R2", "rand_R3"): T[f"random_common_{r[5:]}"] = ({s: r for s in SPECS}, "S-random")
    T["random_individual"] = (rd, "S-random")
    return {k: v for k, v in T.items()}
def mean_hidden(cfg, groups):
    """ordering proxy for 'how much masking': mean over specialists of the hidden-unit share of the training mask (random distributions: their mean severity)"""
    sev = {"clean": 0.0, "rand_R1": 0.25, "rand_R2": 0.375, "rand_R3": 0.5}
    return float(np.mean([int(c[8:]) / len(K.units(groups[s])) if c.startswith("fixed") else sev[c] for s, c in cfg.items()]))
def ece(p, y, bins=10):
    o = np.argsort(p); b = np.array_split(o, bins); return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in b) / len(p))
def metrics(S, N): return (S.sum(0) / N.sum(0))                                  # per-horizon loss
class Scorer:
    """scores any model: fn(scn_name) -> {H: probs}; stores per-network loss sums [nn,4]."""
    def __init__(self, X): self.X = X; self.nets, self.inv = np.unique(X.scenario_id.to_numpy(), return_inverse=True); self.nn = len(self.nets); self.Y = {H: X[f"y{H}"].to_numpy() for H in HS}
    def score(self, probs):
        S = np.zeros((self.nn, 4)); N = np.zeros((self.nn, 4)); au = ec = np.nan
        for k, H in enumerate(HS):
            mk = self.Y[H] >= 0; p = EM.clip(probs[H]); ll = EM.logloss_vec(self.Y[H][mk], p[mk]); S[:, k] = np.bincount(self.inv[mk], weights=ll, minlength=self.nn); N[:, k] = np.bincount(self.inv[mk], minlength=self.nn)
            if H == 30: au = float(roc_auc_score(self.Y[H][mk], p[mk])); ec = ece(p[mk], self.Y[H][mk].astype(float))
        return dict(S=S, N=N, auroc30=au, ece30=ec)
def main():
    X = A.table({"val": "val", "pilot": "planb_pilot", "confirm": "planb_confirm"}[PHASE]); sc = Scorer(X); dseed = 5500 if PHASE == "val" else 9000                    # confirm uses the same scenario-seed offsets as the pilot (frozen); cols = A.feature_cols(X); groups, _ = A.specialist_columns(cols)
    sel = json.load(open(os.path.join(RES, "selection.json"))); T = team_defs(sel, groups); scores = {}
    CONF = ["clean", "fixed_individual", "fixed_common_f50", "random_individual", "random_common_R2"]
    if PHASE == "confirm": T = {k: T[k] for k in CONF}; os.makedirs(OUT, exist_ok=True)
    if PHASE == "val": json.dump({k: dict(cfg=v[0], arm=v[1]) for k, v in T.items()}, open(os.path.join(RES, "team_candidates.json"), "w"), indent=1); log("teams", len(T), list(T))
    for seed in SEEDS:
        t0 = time.time(); bundle = joblib.load(os.path.join(CACHE, "g2_arch_bundle.joblib" if seed == 0 else f"g2_arch_bundle_seed{seed}.joblib")); sysm = bundle["sysm"]; bud = {H: bundle["choice"][H]["budget"] for H in HS}
        cands = joblib.load(os.path.join(CACHE, f"planb_g2_cands_seed{seed}.joblib")); reg = {(s, "clean"): (sysm.agents[s], sysm.oof[s]) for s in SPECS}; reg.update({(s, c): (r["agent"], r["oof"]) for (s, c), r in cands.items()})
        scen = {nm: scen_input(X, nm, seed, sysm.groups, dseed) for nm in (SEL_SCEN if PHASE == "val" else ALL_SCEN)}; pc = {}
        def spec_preds(s, c, nm):                                  # specialists see degraded columns under 'deg' scenarios, and the clean table under feed outages (their output is then masked by avail)
            Xs, _, kind = scen[nm]; key = (s, c, nm if kind == "deg" else "clean")
            if key not in pc: pc[key] = reg[(s, c)][0].predict(Xs if kind == "deg" else X)
            return pc[key]
        tr = A.table("train", days=np.arange(6, 730, 14)); Ytr = SY.labels(tr); fitted = {}
        meta_path = os.path.join(CACHE, f"planb_g2_{'confirm_' if PHASE == 'confirm' else ''}teams_seed{seed}.joblib")
        if PHASE in ("val", "confirm"):
            for name, (cfg, arm) in T.items():
                t1 = time.time(); ag = {s: reg[(s, cfg[s])][0] for s in SPECS}; oo = {s: reg[(s, cfg[s])][1] for s in SPECS}
                fitted[name] = BT.fit_team(name, ag, oo, tr, Ytr, bud, seed); log("seed", seed, "fit", name, round(time.time() - t1), "s")
            joblib.dump({k: (t.meta, t.thr, t.budget) for k, t in fitted.items()}, meta_path)
        else:
            mm = joblib.load(meta_path)
            for name in mm:
                t = BT.Team(name, {s: reg[(s, T[name][0][s])][0] for s in SPECS}); t.meta, t.thr, t.budget = mm[name]; fitted[name] = t
        def team_probs(t, cfg, nm): Xm, av, _ = scen[nm]; preds = {s: spec_preds(s, cfg[s], nm) for s in SPECS}; return {H: t.predict(Xm, av, H, preds) for H in HS}
        for name, t in fitted.items():
            for nm in scen: scores[(name, seed, nm)] = sc.score(team_probs(t, T[name][0], nm))
        log("seed", seed, "teams scored", round(time.time() - t0), "s")
        if PHASE in ("pilot", "confirm"):                           # baselines: Plan A frozen D / A_aug / E_aug, Arm M, matched centralised A_S_aug / E_S_aug
            dA = BT.Team("D_planA", sysm.agents); dA.thr = sysm.thr; dA.budget = bud; dA.meta = {H: bundle["meta"][(H, f"D_b{bud[H]}")] for H in HS}
            ea = joblib.load(os.path.join(CACHE, f"g2_e_aug_seed{seed}.joblib")); cs = joblib.load(os.path.join(CACHE, f"planb_g2_central_s_seed{seed}.joblib")); vecM = np.array([0.75, 0.5, 0.0, 0.25, 0.75, 0.0])           # frozen Arm M profile (pilot selection)
            am = joblib.load(os.path.join(CACHE, f"planb_g2_armM_team_seed{seed}.joblib"))["team"] if PHASE == "pilot" else BT.fit_team("M_frozen", sysm.agents, sysm.oof, tr, Ytr, bud, seed, avail_sets=BT.avail_copies(tr, seed, per_spec_p=[np.zeros(6), vecM]))
            from research.pharma_mas_forecasting.PLAN_B.baselines.central_s import CentralS
            C = CentralS(cs["cols"], cs["agent"], cs["a_models"], cs["meta"]); ev_cols = sysm.cols
            for nm in ALL_SCEN:
                Xm, av, kind = scen[nm]; pr = {s: spec_preds(s, "clean", nm) for s in SPECS}
                scores[("D_planA", seed, nm)] = sc.score({H: dA.predict(Xm, av, H, pr) for H in HS})
                scores[("armM", seed, nm)] = sc.score({H: am.predict(Xm, av, H, pr) for H in HS})
                scores[("A_aug", seed, nm)] = sc.score({H: bundle["aug_model"][H].predict(A.to_matrix(Xm, ev_cols)) for H in HS})
                pe = ea["agent"].predict(Xm); evd = evidence_arrays(Xm, sysm.cols); out = {}
                for H in HS:
                    mdl, thr = ea["meta"][H]; out[H] = mdl.predict(SY.single_agent_features(dict(basic=pe[("basic", H)], deep=pe[("deep", H)], **evd), Xm, H, thr))
                scores[("E_aug", seed, nm)] = sc.score(out)
                scores[("A_S_aug", seed, nm)] = sc.score({H: C.predict_A(Xm, H) for H in HS}); pe = C.agent.predict(Xm); scores[("E_S_aug", seed, nm)] = sc.score({H: C.predict_E(Xm, H, pe) for H in HS})
            log("seed", seed, "baselines scored", round(time.time() - t0), "s")
        if PHASE == "val": joblib.dump(scores, os.path.join(RES, "team_val_scores.joblib"))
    if PHASE == "val": select(scores, sc, T, groups)
    else: joblib.dump(scores, os.path.join(OUT, f"{PHASE}_scores{TAG}.joblib")); flat = [dict(model=m, seed=sd, scenario=n, loss=float(metrics(v["S"], v["N"]).mean()), auroc_H30=v["auroc30"], ece_H30=v.get("ece30", np.nan), **{f"loss_H{H}": float(metrics(v["S"], v["N"])[i]) for i, H in enumerate(HS)}) for (m, sd, n), v in scores.items()]; pd.DataFrame(flat).to_csv(os.path.join(OUT, f"{PHASE}_scores{TAG}.csv"), index=False); log("saved pilot scores")
def select(scores, sc, T, groups):
    rng = np.random.default_rng(0); IDX = [rng.integers(0, sc.nn, sc.nn) for _ in range(B)]; ALL = np.arange(sc.nn)
    def J(idx, name): return np.mean([np.sort([(scores[(name, sd, nm)]["S"][idx].sum(0) / scores[(name, sd, nm)]["N"][idx].sum(0)).mean() for nm in SEL_SCEN])[-2:].mean() for sd in SEEDS])
    out, rows = {}, []
    for fam, arms in (("fixed", ("ref", "S-fixed")), ("random", ("ref", "S-random"))):
        names = [k for k, v in T.items() if v[1] in arms]; names.sort(key=lambda k: mean_hidden(T[k][0], groups)); j0 = {k: J(ALL, k) for k in names}; jb = {k: np.array([J(i, k) for i in IDX]) for k in names}
        best = min(names, key=lambda k: j0[k]); se = {k: float((jb[k] - jb[best]).std()) for k in names}; within = [k for k in names if j0[k] - j0[best] <= se[k]]; pick = within[0]
        gain = j0["clean"] - j0[pick]; clear = pick != "clean" and gain > float((jb["clean"] - jb[pick]).std()); final = pick if clear else "clean"
        out[fam] = dict(best=best, least_masked_within_1SE=pick, clear_winner=bool(clear), selected=final, J=j0, n_candidates=len(names))
        rows += [dict(family=fam, team=k, J=j0[k], mean_hidden_proxy=mean_hidden(T[k][0], groups), se_vs_best=se[k], selected=(k == final)) for k in names]; log(fam, "->", final, "(best", best, "clear" if clear else "no clear winner", ")")
    json.dump(out, open(os.path.join(RES, "team_selection.json"), "w"), indent=1, default=float); pd.DataFrame(rows).to_csv(os.path.join(RES, "team_selection_table.csv"), index=False); print(pd.DataFrame(rows).round(5).to_string())
if __name__ == "__main__": main()
