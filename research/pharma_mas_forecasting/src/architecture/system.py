"""Orchestration of the research architectures (A-E). See docs/architecture.md.

A  centralised ML (one model, all 150 columns)            - src/forecasting/learners
B  independent specialists (each sees its own group only) - reported per specialist (deep view)
C  independent specialists + late fusion (C1 mean-logit, C2 logistic stacker, C3 GBM stacker on logits)
D  coordinated specialists: coordination features + bounded follow-up + GBM meta-model   (PROPOSED)
E  one all-information agent (basic/deep views over all columns) + the same meta-model family
F  LLM coordinator: interface only (not executed; no API access) - see src/agents/llm_stub.py
"""
from __future__ import annotations

import numpy as np

from ..adapters import mapsc_adapter as A
from ..agents.specialist import SpecialistAgent, evidence_arrays
from ..agents.seq_specialist import SeqSpecialistAgent
from ..coordination.coordinator import SPECS, Coordinator, contradictions, logit
from ..fusion import meta as M

H_ALL = A.HORIZONS


def labels(X):
    return {H: X[f"y{H}"].to_numpy().astype(np.int8) for H in H_ALL}


def avail_matrix(X, q, seed):
    """Persistent per-(network, specialist) unavailability: each specialist is down for a whole network w.p. q."""
    sc = X.scenario_id.to_numpy(); u, inv = np.unique(sc, return_inverse=True)
    rng = np.random.default_rng(seed)
    down = rng.random((len(u), len(SPECS))) < q
    return (~down[inv]).astype(np.float32)


def avail_matrix_row(X, q, seed):
    """Independent per-(row, specialist) failures (transient outages)."""
    return (np.random.default_rng(seed).random((len(X), len(SPECS))) >= q).astype(np.float32)


def avail_down(X, down):
    """Structured failure: the listed specialists are unavailable for every row."""
    a = np.ones((len(X), len(SPECS)), np.float32)
    for s in down:
        a[:, SPECS.index(s)] = 0
    return a


def mask_columns(X, avail, groups):
    """Copy of X in which the columns of unavailable specialists are NaN (what a centralised model would see);
    tier/region (network specialist) become 'UNK' so no one-hot/flag survives."""
    Xm = X.copy()
    for j, s in enumerate(SPECS):
        off = avail[:, j] <= 0
        if not off.any():
            continue
        cols = [c for c in groups[s] if c not in ("tier", "region")]
        if cols:
            V = Xm[cols].to_numpy(np.float32, copy=True); V[off] = np.nan; Xm[cols] = V
        for c in ("tier", "region"):
            if c in groups[s]:
                v = Xm[c].astype(object).to_numpy(copy=True); v[off] = "UNK"; Xm[c] = v
    return Xm


class AgentSystem:
    def __init__(self, learner="lgbm", family="gbm"):
        self.learner, self.family = learner, family

    def fit_agents(self, Xtr, seed=0):
        cols = A.feature_cols(Xtr)
        self.groups, orphan = A.specialist_columns(cols)
        assert not orphan, f"unassigned columns: {orphan}"
        assert sorted(sum(self.groups.values(), [])) == sorted(cols), "specialists must partition the feature set"
        self.cols = cols
        Y = labels(Xtr); g = Xtr.scenario_id.to_numpy()
        Ag = SeqSpecialistAgent if self.family == "gru" else SpecialistAgent
        self.agents = {s: Ag(s, self.groups[s], self.learner) for s in SPECS}
        self.single = Ag("all", cols, self.learner)
        self.oof = {}
        for s, ag in self.agents.items():
            self.oof[s] = ag.fit_oof(Xtr, g, Y, seed)
        self.oof["all"] = self.single.fit_oof(Xtr, g, Y, seed)
        return self

    # ------------------------------------------------------------------ findings
    def predict_all(self, X):
        """Raw (clean-input) predictions of every specialist view/horizon for rows X (cache this per split)."""
        return {s: ag.predict(X) for s, ag in self.agents.items()}

    def findings(self, X, avail=None, H=30, oof=None, pred=None):
        """Per-specialist structured findings for horizon H. If oof is given (training rows) use out-of-fold probabilities."""
        n = len(X); S = len(SPECS)
        f = {k: np.full((n, S), np.nan, np.float32) for k in ("basic", "deep", "stale", "missing", "evidence")}
        for j, s in enumerate(SPECS):
            ag = self.agents[s]
            pr = oof[s] if oof is not None else (pred[s] if pred is not None else ag.predict(X))
            f["basic"][:, j], f["deep"][:, j] = pr[("basic", H)], pr[("deep", H)]
            ev = ag.evidence(X)
            f["stale"][:, j], f["missing"][:, j], f["evidence"][:, j] = ev["stale"], ev["missing"], ev["evidence"]
        return f

    def single_findings(self, X, H, oof=None):
        pr = oof["all"] if oof is not None else self.single.predict(X)
        ev = evidence_arrays(X, self.cols)
        return dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **ev)


# --------------------------------------------------------------------------------------------- meta layer bundle
def single_agent_features(sf, X, H, thr_all):
    """Meta features for E (one all-information agent): its basic/deep logits + global evidence descriptors."""
    cons = contradictions(X); con_any = np.sum([v for v in cons.values()], 0).astype(np.float32)
    f = dict(lp_basic=logit(sf["basic"]), lp_deep=logit(sf["deep"]), stale=sf["stale"], missing=sf["missing"], evidence=sf["evidence"],
             con_total=con_any, **{f"con_{k}": v.astype(np.float32) for k, v in cons.items()})
    f["lp_elev"] = (f["lp_basic"] > thr_all).astype(np.float32)
    return f
