"""The locked lexicographic selection rule (spec §10) and the epsilon_W procedure (spec §11)."""
from __future__ import annotations

import numpy as np

TIE = 0.01
EPSILON_W_UNAVAILABLE = ("The simulator has no shelf life, expiry or disposal, so expired units W do not exist for the "
                         "Default Buyer or any candidate; no defensible epsilon_W can be set.")


class NoTolerance(RuntimeError):
    pass


def epsilon_w(default_buyer_expired):
    """default_buyer_expired: (networks, replicates) expired units of the Default Buyer ONLY. 95th percentile of the
    absolute per-network difference between replicate pairs. None / NaN input -> None (cannot be set)."""
    if default_buyer_expired is None:
        return None
    x = np.asarray(default_buyer_expired, float)
    if x.ndim != 2 or x.shape[1] < 2 or x.size == 0 or not np.isfinite(x).all():
        return None
    i, j = np.triu_indices(x.shape[1], 1)
    return float(np.percentile(np.abs(x[:, i] - x[:, j]), 95))


def select(candidates, baseline_w, eps):
    """candidates: [dict(name, violations, expired, unmet_critical, unmet_total, cost)].
    -> dict(selected=name|None, reason, survivors). Raises NoTolerance when the expiry guardrail cannot be evaluated."""
    feasible = [c for c in candidates if c["violations"] == 0]                          # stage 1: zero tolerance
    if not feasible:
        return dict(selected=None, reason="no feasible candidate", survivors=[])
    if eps is None or baseline_w is None or any(c.get("expired") is None for c in feasible):
        raise NoTolerance(EPSILON_W_UNAVAILABLE)
    ok = [c for c in feasible if c["expired"] <= baseline_w + eps]                      # stage 2
    if not ok:
        return dict(selected=None, reason="no candidate passes the expiry guardrail", survivors=[])
    best_crit = min(c["unmet_critical"] for c in ok)                                    # stage 3
    ok = [c for c in ok if c["unmet_critical"] <= best_crit * (1 + TIE) + 1e-9]
    best_total = min(c["unmet_total"] for c in ok)
    band = [c for c in ok if c["unmet_total"] <= best_total * (1 + TIE) + 1e-9]         # stage 4
    win = min(band, key=lambda c: (c["cost"], c["unmet_critical"], c["unmet_total"], c["name"]))
    return dict(selected=win["name"], reason="lowest cost within 1 % of best shortage", survivors=[c["name"] for c in band])
