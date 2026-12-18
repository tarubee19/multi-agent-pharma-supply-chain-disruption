"""Inference-only OOD scoring of FROZEN checkpoints (no training, no recalibration, no selection). One seed per invocation.
  SEEDS=2 python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/run_ood.py            # OOD scenarios on planb_ood  -> results/ood_scores_seed2.joblib
  MODE=repro SEEDS=2 python ...run_ood.py                                                              # code-path check: re-scores the already-analysed confirmation 'avail100' (clean) scenario and compares to the stored numbers
Models: clean (Plan A D team), random_individual, fixed_individual (secondary), A_S_aug, E_S_aug, plus A_aug/E_aug (supporting, for the differential-benefit analysis)."""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))); os.environ.setdefault("GEN", "g2")
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.PLAN_B.coordination import build_team as BT, team_compare as TC
from research.pharma_mas_forecasting.PLAN_B.baselines.central_s import CentralS
from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = A.CACHE.replace("tables", ""); PB = os.path.join(A.PKG, "PLAN_B"); HS = BT.HS; RES = os.path.join(HERE, "results")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "2,3,4,5").split(",")]; MODE = os.environ.get("MODE", "ood")
log = lambda *a: print(time.strftime("%H:%M:%S"), "ood", MODE, *a, flush=True)
def ece(p, y, bins=10):
    o = np.argsort(p); b = np.array_split(o, bins); return float(sum(len(i) * abs(p[i].mean() - y[i].mean()) for i in b) / len(p))
class Scorer:
    def __init__(self, X): self.nets, self.inv = np.unique(X.scenario_id.to_numpy(), return_inverse=True); self.nn = len(self.nets); self.Y = {H: X[f"y{H}"].to_numpy() for H in HS}
    def score(self, probs):
        S = np.zeros((self.nn, 4)); Sb = np.zeros((self.nn, 4)); N = np.zeros((self.nn, 4)); out = dict(auroc={}, ece={})
        for k, H in enumerate(HS):
            mk = self.Y[H] >= 0; p = EM.clip(probs[H]); y = self.Y[H][mk]; ll = EM.logloss_vec(y, p[mk]); S[:, k] = np.bincount(self.inv[mk], weights=ll, minlength=self.nn)
            Sb[:, k] = np.bincount(self.inv[mk], weights=(p[mk] - y) ** 2, minlength=self.nn); N[:, k] = np.bincount(self.inv[mk], minlength=self.nn)
            out["auroc"][H] = float(roc_auc_score(y, p[mk])); out["ece"][H] = ece(p[mk], y.astype(float))
            if H == 30:                                                  # logistic recalibration diagnostics on the logit scale (diagnostic only; probabilities are NOT recalibrated)
                lg = np.log(p[mk] / (1 - p[mk]))[:, None]; m = LogisticRegression(C=1e6, max_iter=200).fit(lg, y); out["cal_slope30"] = float(m.coef_[0, 0]); out["cal_int30"] = float(m.intercept_[0])
        out.update(S=S, Sb=Sb, N=N); return out
def load_models(seed, X, cols, groups):
    b = joblib.load(os.path.join(CACHE, f"g2_arch_bundle_seed{seed}.joblib")); sysm = b["sysm"]; bud = {H: b["choice"][H]["budget"] for H in HS}
    cands = joblib.load(os.path.join(CACHE, f"planb_g2_cands_seed{seed}.joblib")); reg = {(s, "clean"): sysm.agents[s] for s in SPECS}; reg.update({(s, c): r["agent"] for (s, c), r in cands.items()}); del cands
    sel = json.load(open(os.path.join(PB, "results", "pilot", "selection.json"))); TD = TC.team_defs(sel, groups); tm = joblib.load(os.path.join(CACHE, f"planb_g2_confirm_teams_seed{seed}.joblib")); teams = {}
    for name in ("clean", "fixed_individual", "random_individual"):
        cfg = TD[name][0]; t = BT.Team(name, {s: reg[(s, cfg[s])] for s in SPECS}); t.meta, t.thr, t.budget = tm[name]; teams[name] = (t, cfg)
    ea = joblib.load(os.path.join(CACHE, f"g2_e_aug_seed{seed}.joblib")); cs = joblib.load(os.path.join(CACHE, f"planb_g2_central_s_seed{seed}.joblib")); C = CentralS(cs["cols"], cs["agent"], cs["a_models"], cs["meta"])
    return b, sysm, reg, teams, ea, C
def score_scenario(Xs, Xv, sc, seed, b, sysm, reg, teams, ea, C, ev_cols):
    """Xs: the (possibly degraded) table seen by every model; availability = all ones (information degrades inside feeds; no feed is flagged unavailable)."""
    av = np.ones((len(Xs), 6), np.float32); pc = {}; res = {}
    def sp(s, cid):
        if (s, cid) not in pc: pc[(s, cid)] = reg[(s, cid)].predict(Xs)
        return pc[(s, cid)]
    for name, (t, cfg) in teams.items(): preds = {s: sp(s, cfg[s]) for s in SPECS}; res[name] = sc.score({H: t.predict(Xs, av, H, preds) for H in HS})
    res["A_S_aug"] = sc.score({H: C.predict_A(Xs, H) for H in HS}); pe = C.agent.predict(Xs); res["E_S_aug"] = sc.score({H: C.predict_E(Xs, H, pe) for H in HS})
    res["A_aug"] = sc.score({H: b["aug_model"][H].predict(A.to_matrix(Xs, ev_cols)) for H in HS})
    pe = ea["agent"].predict(Xs); evd = TC.evidence_arrays(Xs, sysm.cols); out = {}
    for H in HS: mdl, thr = ea["meta"][H]; out[H] = mdl.predict(SY.single_agent_features(dict(basic=pe[("basic", H)], deep=pe[("deep", H)], **evd), Xs, H, thr))
    res["E_aug"] = sc.score(out); return res
def main():
    if MODE == "repro":
        X0 = A.table("planb_confirm"); cols = A.feature_cols(X0); groups, _ = A.specialist_columns(cols); scen = {"avail100": X0}; valid = np.ones(len(X0), bool)
    else:
        X0 = pd.read_parquet(os.path.join(HERE, "data", "planb_ood.parquet")); cols = A.feature_cols(X0); groups, _ = A.specialist_columns(cols); valid = T.valid_rows(X0); scen = None
    scales = json.load(open(os.path.join(HERE, "noise_scales.json")))["scales"]; Xv = X0[valid].reset_index(drop=True); sc = Scorer(Xv); out = {}
    for seed in SEEDS:
        t0 = time.time(); b, sysm, reg, teams, ea, C = load_models(seed, Xv, cols, groups); log("seed", seed, "models loaded", round(time.time() - t0), "s")
        names = list(scen) if scen else T.SCENARIOS
        for nm in names:
            t1 = time.time(); Xs = scen[nm] if scen else T.build_scenario(X0, cols, nm, seed, scales)[0]; Xs = Xs[valid].reset_index(drop=True) if scen is None else Xs
            if scen is None and nm != "clean": assert (Xs[T.PROTECTED].to_numpy() == Xv[T.PROTECTED].to_numpy()).all()
            r = score_scenario(Xs, Xv, sc, seed, b, sysm, reg, teams, ea, C, sysm.cols)
            for m, v in r.items(): out[(m, seed, nm)] = v
            log("seed", seed, nm, {m: round(float((v["S"].sum(0) / v["N"].sum(0)).mean()), 5) for m, v in r.items()}, round(time.time() - t1), "s")
        if MODE == "repro":
            ref = pd.read_csv(os.path.join(PB, "results", "confirmation", f"confirm_scores_seeds{seed}.csv")); ref = ref[(ref.seed == seed) & (ref.scenario == "avail100")].set_index("model").loss
            cmp = {m: (float((out[(m, seed, "avail100")]["S"].sum(0) / out[(m, seed, "avail100")]["N"].sum(0)).mean()), float(ref[{"clean": "clean"}.get(m, m)])) for m in out_models(out, seed)}
            log("REPRO", {m: (round(a, 6), round(b_, 6), round(abs(a - b_), 8)) for m, (a, b_) in cmp.items()}); json.dump({m: dict(ood_pipeline=a, stored=b_, abs_diff=abs(a - b_)) for m, (a, b_) in cmp.items()}, open(os.path.join(RES, f"repro_check_seed{seed}.json"), "w"), indent=1)
        else: joblib.dump({k: v for k, v in out.items() if k[1] == seed}, os.path.join(RES, f"ood_scores_seed{seed}.joblib"))
        del b, sysm, reg, teams, ea, C
def out_models(out, seed): return sorted({k[0] for k in out if k[1] == seed})
if __name__ == "__main__": main()
