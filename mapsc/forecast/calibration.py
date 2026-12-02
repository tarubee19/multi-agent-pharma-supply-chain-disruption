"""
Phase 3 - probability calibration fitted on VALIDATION data only.

Method choice by 2-fold cross-fitting over validation NETWORKS (fit on half A, score on half B and vice versa);
lowest out-of-fold log loss wins, ties (< 0.5%) go to the simpler method (raw < platt < isotonic). Isotonic is
considered only when each half has >= MIN_POS_ISO positives. The chosen method is then refit on all of val.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

MIN_POS_ISO = 200
ORDER = ["raw", "platt", "isotonic"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Calibrator:
    def __init__(self, method="raw"):
        self.method = method
        self.fitted_on = None

    def fit(self, p, y, tag="val"):
        y = np.asarray(y).astype(int)
        if self.method == "platt":
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        elif self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(p, y)
        self.fitted_on = tag
        return self

    def predict(self, p):
        if self.method == "raw":
            return np.clip(p, 1e-6, 1 - 1e-6)
        if self.method == "platt":
            return np.clip(self.m.predict_proba(logit(p)[:, None])[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(self.m.predict(p), 1e-6, 1 - 1e-6)


def select(p, y, groups, seed=0):
    """Cross-fitted choice of calibration method on validation data. Returns (Calibrator fitted on all val, report)."""
    y = np.asarray(y).astype(int)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    half = set(rng.choice(ug, len(ug) // 2, replace=False))
    A = np.array([g in half for g in groups]); B = ~A
    rep = {}
    for m in ORDER:
        if m == "isotonic" and min(y[A].sum(), y[B].sum()) < MIN_POS_ISO:
            rep[m] = dict(skipped=f"fewer than {MIN_POS_ISO} positives per half")
            continue
        oof = np.empty(len(y))
        for tr, te in ((A, B), (B, A)):
            oof[te] = Calibrator(m).fit(p[tr], y[tr]).predict(p[te])
        rep[m] = dict(oof_log_loss=float(log_loss(y, oof, labels=[0, 1])), oof_brier=float(np.mean((oof - y) ** 2)))
    cand = [m for m in ORDER if "oof_log_loss" in rep[m]]
    best = min(cand, key=lambda m: rep[m]["oof_log_loss"])
    for m in cand:                                      # prefer simpler if within 0.5%
        if rep[m]["oof_log_loss"] <= rep[best]["oof_log_loss"] * 1.005:
            best = m
            break
    rep["chosen"] = best
    return Calibrator(best).fit(p, y, "val"), rep
