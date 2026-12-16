"""PLAN B specialist candidates. A `MaskedSpecialist` is Plan A's SpecialistAgent (same views, learner, folds, budget) with the matrix builder replaced by the
UNK->NaN-aware one and an OOF routine that trains on a MASKED copy of the training networks but predicts the CLEAN held-out fold (out-of-fold outputs for meta training).
Specialists only ever see their own columns."""
from __future__ import annotations
import os, sys, time
import numpy as np, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.agents.specialist import SpecialistAgent
from research.pharma_mas_forecasting.src.forecasting import learners
from research.pharma_mas_forecasting.PLAN_B.training import masking as K
class MaskedSpecialist(SpecialistAgent):
    def _mat(self, X, vc): return K.matrix(X, vc)
    def fit_oof_masked(self, Xclean, Xmasked, groups, Y, seed=0):
        """models trained on Xmasked rows of the other folds; OOF predictions on Xclean rows of the held-out fold. Identical fold/seed logic to Plan A fit_oof."""
        oof = {}; folds = self.folds(groups, seed)
        for view, vc in self.views.items():
            Mm, Mc = self._mat(Xmasked, vc), self._mat(Xclean, vc)
            for H in self.horizons:
                y = Y[H]; p = np.full(len(Xclean), np.nan); ms = []
                for k, (tr, te) in enumerate(folds):
                    tr = tr[y[tr] >= 0]; m = learners.make(self.learner, seed=seed + k).fit(Mm[tr], y[tr]); ms.append(m); p[te] = m.predict(Mc[te])
                self.models[(view, H)] = ms; oof[(view, H)] = p
        return oof
def from_plan_a(agent):
    """Wrap a Plan A (clean-trained) specialist so it predicts through the Plan B matrix builder (identical output when nothing is masked)."""
    m = MaskedSpecialist(agent.name, agent.cols, agent.learner, agent.horizons); m.models = agent.models; return m
RANDOM_DISTS = {"rand_R1": (0.0, 0.25, 0.5), "rand_R2": (0.0, 0.25, 0.5, 0.75), "rand_R3": (0.25, 0.5, 0.75)}   # S-random severity distributions (uniform over the listed levels, per network)
def candidate_ids(cols):
    """distinct realised candidates for one specialist: clean, fixed n_hide values (merged when equal), random."""
    nu = len(K.units(cols)); nhs = sorted({K.n_hide(f, nu) for f in K.SEVERITIES if f > 0})
    return ["clean"] + [f"fixed_nh{n}" for n in nhs] + list(RANDOM_DISTS)
def train_candidate(spec, cols, cid, Xtr, groups, Y, seed, hseed):
    """Xtr: clean training table (only `cols` and scenario_id are read). Returns dict(agent, oof, info)."""
    ag = MaskedSpecialist(spec, cols, "lgbm"); sub = Xtr[["scenario_id"] + [c for c in cols]]; t0 = time.time()
    if cid == "clean": Xm = sub; info = dict(hidden_frac=0.0)
    elif cid in RANDOM_DISTS:
        nets, inv = K.network_index(sub); sev = K.random_severities(len(nets), hseed, grid=RANDOM_DISTS[cid])
        Xm, h, un = K.mask_table_for_spec(sub, cols, per_network_f=sev, seed=hseed); info = dict(severities=np.unique(sev, return_counts=True)[1].tolist(), hidden_frac=float(h.mean()))
    else:
        nh = int(cid.replace("fixed_nh", "")); nu = len(K.units(cols)); f = next(f for f in K.SEVERITIES if f > 0 and K.n_hide(f, nu) == nh)
        Xm, h, un = K.mask_table_for_spec(sub, cols, f=f, seed=hseed); info = dict(f_used_for_draw=f, n_hide=nh, hidden_unit_share=float(h.mean()))
    oof = ag.fit_oof_masked(sub, Xm, groups, Y, seed); info["seconds"] = round(time.time() - t0, 1)
    return dict(agent=ag, oof=oof, info=info)
