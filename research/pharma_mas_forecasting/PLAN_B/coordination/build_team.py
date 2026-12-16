"""PLAN B teams: six specialists (any mix of Plan B candidates) + Plan A's unchanged coordinator + GBM meta-model trained with Plan A's recipe.
`fit_team` is an isolated adapter of Plan A `train_arch.py` (lines 53-76, D at a fixed follow-up budget: the budget chosen by Plan A on validation is reused, not re-searched).
Meta features come from OOF specialist outputs on the clean training rows with persistent per-network availability copies (AUG copies). Nothing from val/test/pilot/confirm enters fitting."""
from __future__ import annotations
import numpy as np
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.coordination.coordinator import Coordinator, SPECS, FUNCS, logit
from research.pharma_mas_forecasting.src.fusion import meta as M
HS = (7, 14, 30, 60)
def findings(agents, X, H, preds):
    """Plan A AgentSystem.findings for arbitrary (possibly masked) table X; preds[s] = {(view,H): probs}."""
    n = len(X); f = {k: np.full((n, 6), np.nan, np.float32) for k in ("basic", "deep", "stale", "missing", "evidence")}
    for j, s in enumerate(SPECS):
        f["basic"][:, j], f["deep"][:, j] = preds[s][("basic", H)], preds[s][("deep", H)]; ev = evidence_arrays(X, agents[s].cols)
        f["stale"][:, j], f["missing"][:, j], f["evidence"][:, j] = ev["stale"], ev["missing"], ev["evidence"]
    return f
def avail_copies(tr, seed, qs=(0.0, 0.2, 0.4), per_spec_p=None):
    """Plan A: copy k has persistent per-(network,specialist) outage prob q_k (seed 100+k+1000*SEED). Arm M: per_spec_p = list of per-copy 6-vectors of outage probabilities."""
    if per_spec_p is None: return [SY.avail_matrix(tr, q, 100 + k + 1000 * seed) for k, q in enumerate(qs)]
    out = []
    for k, p in enumerate(per_spec_p):
        sc = tr.scenario_id.to_numpy(); u, inv = np.unique(sc, return_inverse=True); down = np.random.default_rng(100 + k + 1000 * seed).random((len(u), 6)) < np.asarray(p)[None, :]
        out.append((~down[inv]).astype(np.float32))
    return out
class Team:
    def __init__(self, name, agents): self.name, self.agents, self.meta, self.thr, self.budget = name, agents, {}, {}, {}
    def predict_specialists(self, X): return {s: self.agents[s].predict(X) for s in SPECS}
    def predict(self, X, avail, H, preds=None):
        preds = preds or self.predict_specialists(X); f = findings(self.agents, X, H, preds); c = Coordinator(budget=self.budget[H]); c.thr = self.thr
        return self.meta[H].predict(c.coordinate(H, f, avail, X))
def fit_team(name, agents, oof, tr, Ytr, budgets, seed, avail_sets=None, horizons=HS):
    """agents {spec: agent}, oof {spec: {(view,H): OOF probs on the clean train rows}}. avail_sets: list of availability matrices (default Plan A's three copies)."""
    t = Team(name, agents); t.budget = dict(budgets); avail_sets = avail_sets or avail_copies(tr, seed); t.thr = {}
    for H in horizons:
        c = Coordinator(); ftr = findings(agents, tr, H, oof); c.fit_thresholds(H, {s: logit(ftr["basic"][:, j]) for j, s in enumerate(SPECS)}); t.thr[H] = c.thr[H]
    for H in horizons:
        ftr = findings(agents, tr, H, oof); fs = []
        for av in avail_sets:
            cc = Coordinator(budget=t.budget[H]); cc.thr = t.thr; fs.append(cc.coordinate(H, ftr, av, tr))
        feats = {k: np.concatenate([f[k] for f in fs]) for k in fs[0]}; y = np.concatenate([Ytr[H]] * len(avail_sets)); m = y >= 0
        t.meta[H] = M.GBMStacker(seed=seed).fit(M.subset(feats, m), y[m])
    return t
