"""
Phase 3 - interpretation on held-out VALIDATION rows: grouped (family) and single-feature permutation importance.
Importance describes what the model uses; it is not causal evidence.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from .features import feature_family
from .train import proba


def permutation_importance(model, X, y, cols, groups=None, repeats=2, seed=0):
    """Drop in AUPRC and rise in log loss when a feature (or a whole family) is shuffled across rows."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p0 = proba(model, X, cols)
    base = dict(auprc=average_precision_score(y, p0), log_loss=log_loss(y, p0, labels=[0, 1]))
    groups = groups or {c: [c] for c in cols}
    out = {}
    for name, members in groups.items():
        d_ap, d_ll = [], []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            for c in members:
                Xp[c] = X[c].to_numpy()[perm]
            p = proba(model, Xp, cols)
            d_ap.append(base["auprc"] - average_precision_score(y, p)); d_ll.append(log_loss(y, p, labels=[0, 1]) - base["log_loss"])
        out[name] = dict(auprc_drop=float(np.mean(d_ap)), log_loss_rise=float(np.mean(d_ll)))
    return base, out


def family_groups(cols):
    g = {}
    for c in cols:
        g.setdefault(feature_family(c), []).append(c)
    return g
