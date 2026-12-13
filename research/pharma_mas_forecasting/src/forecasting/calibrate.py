"""Probability calibration fitted on VALIDATION only; Platt used only if it beats raw by >0.5% in network-grouped 2-fold CV."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from ..coordination.coordinator import logit


class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=500).fit(logit(p)[:, None], y); return self

    def predict(self, p):
        return self.m.predict_proba(logit(p)[:, None])[:, 1]


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def choose(p_val, y_val, groups):
    """Return (name, calibrator|None, cv_logloss dict)."""
    oof = np.zeros(len(p_val))
    for tr, te in GroupKFold(2).split(p_val, groups=groups):
        oof[te] = Platt().fit(p_val[tr], y_val[tr]).predict(p_val[te])
    raw, pl = ll(y_val, p_val), ll(y_val, oof)
    if pl < raw * 0.995:
        return "platt", Platt().fit(p_val, y_val), dict(raw=raw, platt=pl)
    return "raw", None, dict(raw=raw, platt=pl)
