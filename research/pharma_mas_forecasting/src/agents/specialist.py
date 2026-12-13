"""Learned specialist agents. Each specialist sees ONLY its own feature group (partial observability) and returns a
structured finding per (node, day): probability (from its own ML model), staleness, missing share, evidence count.
Two views: 'basic' (cheap summary columns) and 'deep' (full group, obtained on a coordinator follow-up request).
Probabilities come only from fitted ML models; nothing is invented by rules."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

from ..adapters import mapsc_adapter as A
from ..forecasting import learners

BASIC_TOKENS = ("__last", "__age", "__never", "__z", "__prob", "__n_open", "__n30", "net_", "al_days_since_leading",
                "ext_trade_risk__last")
FOLDS = 3


def basic_cols(cols):
    return [c for c in cols if c in ("tier", "region") or any(t in c for t in BASIC_TOKENS)]


def evidence_arrays(X, cols):
    """Per-row evidence descriptors from the specialist's own columns (all observable at t)."""
    age_c = [c for c in cols if c.endswith("__age") or c == "al_days_since_leading"]
    nev_c = [c for c in cols if c.endswith("__never")]
    n30_c = [c for c in cols if c.startswith("al_") and c.endswith("__n30") and "rumour" not in c and "resolved" not in c]
    z_c = [c for c in cols if c.endswith("__z")]
    age = X[age_c].to_numpy(np.float32) if age_c else np.full((len(X), 1), np.nan, np.float32)
    with np.errstate(all="ignore"):
        stale = np.nanmin(np.where(np.isnan(age), np.inf, age), 1)
        stale = np.where(np.isinf(stale), np.nan, stale)
        miss = X[nev_c].to_numpy(np.float32).mean(1) if nev_c else np.zeros(len(X), np.float32)
        ev = np.zeros(len(X), np.float32)
        if n30_c:
            ev += (X[n30_c].to_numpy(np.float32) > 0).sum(1)
        if z_c:
            ev += (np.nan_to_num(X[z_c].to_numpy(np.float32)) >= 2).sum(1)
        if "ext_storm__prob" in cols:
            ev += (X["ext_storm__prob"].to_numpy() > 0.3)
        if "ext_port__prob" in cols:
            ev += (X["ext_port__prob"].to_numpy() > 0.3)
    return dict(stale=stale.astype(np.float32), missing=miss.astype(np.float32), evidence=ev.astype(np.float32))


class SpecialistAgent:
    def __init__(self, name, cols, learner="lgbm", horizons=A.HORIZONS):
        self.name, self.cols, self.learner, self.horizons = name, list(cols), learner, tuple(horizons)
        self.views = {"basic": basic_cols(self.cols), "deep": list(self.cols)}
        self.models = {}                                       # (view,H) -> [fold models]

    def _mat(self, X, vc):
        return A.to_matrix(X, vc)

    @staticmethod
    def folds(groups, seed):
        """seed 0 keeps the original deterministic GroupKFold; other seeds draw a random network->fold assignment."""
        n = len(groups)
        if seed == 0:
            return list(GroupKFold(FOLDS).split(np.zeros(n), groups=groups))
        u, inv = np.unique(groups, return_inverse=True)
        fid = np.random.default_rng(10_000 + seed).permutation(len(u)) % FOLDS
        f = fid[inv]
        return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(FOLDS)]

    def fit_oof(self, X, groups, Y, seed=0):
        """Fit fold models; return out-of-fold probabilities {(view,H): p over ALL rows} (rows with y<0 are scored too)."""
        oof = {}
        for view, vc in self.views.items():
            M = self._mat(X, vc)
            for H in self.horizons:
                y = Y[H]; p = np.full(len(X), np.nan); ms = []
                for k, (tr, te) in enumerate(self.folds(groups, seed)):
                    tr = tr[y[tr] >= 0]
                    m = learners.make(self.learner, seed=seed + k).fit(M[tr], y[tr]); ms.append(m); p[te] = m.predict(M[te])
                self.models[(view, H)] = ms; oof[(view, H)] = p
        return oof

    def predict(self, X):
        out = {}
        for view, vc in self.views.items():
            M = self._mat(X, vc)
            for H in self.horizons:
                out[(view, H)] = np.mean([m.predict(M) for m in self.models[(view, H)]], 0)
        return out

    def evidence(self, X):
        return evidence_arrays(X, self.cols)
