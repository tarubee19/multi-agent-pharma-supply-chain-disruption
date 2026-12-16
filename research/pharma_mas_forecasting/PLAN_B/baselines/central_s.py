"""MATCHED centralised comparators for Plan B (A_S_aug, E_S_aug). Plan A's A_aug / E_aug saw only feed-level outages; these also see the SAME within-feed unit masking the
Plan B specialists are trained under. Training stack (all from the TRAIN split only), 6 copies of every row:
  3 feed-outage copies exactly as Plan A (q in {0,.2,.4}, seeds 100+k+1000*SEED) + 3 unit-degradation copies (every specialist's own signal units hidden at f in {.25,.5,.75},
  persistent per network, seeds 7000+k+1000*SEED). Same learner, budget (LightGBM 200 trees / 15 leaves), folds, meta family as Plan A's A_aug / E_aug. Missing stays NaN (K.matrix).
No selection step (no tunable masking level), so the tuning budget is the same or smaller than the specialist search (it is a fixed mixture covering the candidate range).
    SEED=0 python -W ignore research/pharma_mas_forecasting/PLAN_B/baselines/central_s.py"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
os.environ.setdefault("GEN", "g2")
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.forecasting import learners
from research.pharma_mas_forecasting.src.fusion import meta as M
from research.pharma_mas_forecasting.src.coordination.coordinator import logit
from research.pharma_mas_forecasting.PLAN_B.training import masking as K
from research.pharma_mas_forecasting.PLAN_B.training.specialists import MaskedSpecialist
from research.pharma_mas_forecasting.PLAN_B.evaluation import val_scenarios as VS
CACHE = A.CACHE.replace("tables", ""); AUG_Q = (0.0, 0.2, 0.4); DEG_F = (0.25, 0.5, 0.75)
log = lambda *a: print(time.strftime("%H:%M:%S"), "central_s", *a, flush=True)
def stack_tables(tr, groups, seed):
    mats = [SY.mask_columns(tr, SY.avail_matrix(tr, q, 100 + k + 1000 * seed), groups) for k, q in enumerate(AUG_Q)]
    mats += [VS.degrade_all(tr, groups, f, 7000 + k + 1000 * seed) for k, f in enumerate(DEG_F)]
    return pd.concat(mats, ignore_index=True), len(mats)
class CentralS:
    def __init__(self, cols, agent=None, a_models=None, meta=None): self.cols, self.agent, self.a_models, self.meta = cols, agent, a_models, meta
    def predict_A(self, X, H): M_ = K.matrix(X, self.cols); return self.a_models[H].predict(M_)
    def predict_E(self, X, H, pr=None):
        pr = pr or self.agent.predict(X); ev = evidence_arrays(X, self.cols); mdl, thr = self.meta[H]
        return mdl.predict(SY.single_agent_features(dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **ev), X, H, thr))
if __name__ == "__main__":
    SEED = int(os.environ.get("SEED", "0")); bundle = joblib.load(os.path.join(CACHE, "g2_arch_bundle.joblib" if SEED == 0 else f"g2_arch_bundle_seed{SEED}.joblib")); sysm = bundle["sysm"]; cols = sysm.cols
    tr = A.table("train", days=np.arange(6, 730, 14)); Y = SY.labels(tr); stack, nc = stack_tables(tr, sysm.groups, SEED); log("stack", len(stack), "rows,", nc, "copies")
    Ys = {H: np.concatenate([Y[H]] * nc) for H in A.HORIZONS}; g = np.concatenate([tr.scenario_id.to_numpy()] * nc); out = dict(cols=cols, a_models={}, meta={})
    t0 = time.time(); Ms = K.matrix(stack, cols)
    for H in A.HORIZONS:
        m = Ys[H] >= 0; out["a_models"][H] = learners.LGBM(seed=SEED).fit(Ms[m], Ys[H][m]); log("A_S_aug H", H, round(time.time() - t0), "s")
    del Ms; t0 = time.time(); ag = MaskedSpecialist("all_S_aug", cols, "lgbm"); oof = ag.fit_oof(stack, g, Ys, SEED); log("E_S_aug agent", round(time.time() - t0), "s"); out["agent"] = ag
    ev = evidence_arrays(stack, cols)
    for H in A.HORIZONS:
        sf = dict(basic=oof[("basic", H)], deep=oof[("deep", H)], **ev); thr = float(np.nanquantile(logit(sf["basic"]), 0.9)); ef = SY.single_agent_features(sf, stack, H, thr)
        names = [k for k in ef if not k.startswith("_")]; m = Ys[H] >= 0; out["meta"][H] = (M.GBMStacker(names=names, seed=SEED).fit({k: v[m] for k, v in ef.items() if k in names}, Ys[H][m]), thr)
    joblib.dump(out, os.path.join(CACHE, f"planb_g2_central_s_seed{SEED}.joblib")); log("saved")
