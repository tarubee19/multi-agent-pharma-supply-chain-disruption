"""Fusion layers. All probabilities come from fitted models or from deterministic averaging of fitted models' outputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..coordination.coordinator import SPECS, logit
from ..forecasting import learners

LATE_MEAN = "late_mean_logit"


def late_mean(find_view, avail):
    """C1: untrained late fusion = mean of available specialists' logits, mapped back (no fitting at all; no calibration)."""
    lp = np.where(avail > 0, logit(find_view), np.nan)
    m = np.nanmean(lp, 1)
    m = np.where(np.isnan(m), np.nanmedian(m), m)
    return 1 / (1 + np.exp(-m))


def late_max(find_view, avail):
    lp = np.where(avail > 0, logit(find_view), -np.inf); m = lp.max(1); m = np.where(np.isfinite(m), m, -6)
    return 1 / (1 + np.exp(-m))


def frame(feats, names):
    return np.column_stack([feats[n] for n in names]).astype(np.float32)


class LRStacker:
    """C2: logistic regression on specialist logits (+ availability); unavailable logits are set to 0 with the indicator."""
    def fit(self, feats, y, C=1.0):
        self.names = [f"lp_{s}" for s in SPECS] + [f"avail_{s}" for s in SPECS]
        X = np.nan_to_num(frame(feats, self.names)); self.m = LogisticRegression(C=C, max_iter=500).fit(X, y); return self

    def predict(self, feats):
        return self.m.predict_proba(np.nan_to_num(frame(feats, self.names)))[:, 1]


class GBMStacker:
    """C3 / D / E: LightGBM meta-model on a named subset of coordination features (NaN-native)."""
    def __init__(self, names=None, exclude_prefixes=(), n=200, leaves=15, lr=0.05, seed=0):
        self.names, self.excl, self.kw, self.seed = names, tuple(exclude_prefixes), dict(n=n, leaves=leaves, lr=lr), seed

    def _cols(self, feats):
        ns = self.names or [k for k in feats if not k.startswith("_")]
        return [k for k in ns if not k.startswith(self.excl)]

    def fit(self, feats, y):
        self.cols = self._cols(feats)
        self.m = learners.LGBM(seed=self.seed, min_child=300, **self.kw).fit(frame(feats, self.cols), y); return self

    def predict(self, feats):
        return self.m.predict(frame(feats, self.cols))


def subset(feats, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in feats.items()}
