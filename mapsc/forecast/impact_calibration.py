"""
Phase 4 - spread calibration of the joint impact sampler (validation only).

2-fold cross-fitting over validation networks: residual pool from fold A, interval coverage measured on fold B and
vice versa. If the cross-fitted 80% coverage of severity or log-duration is off by more than 3 percentage points,
a single multiplicative residual scale is chosen from a grid to bring 80% coverage closest to nominal.
"""
from __future__ import annotations

import copy

import numpy as np

from .impact_evaluate import coverage_from_samples

GRID = (0.8, 0.9, 1.0, 1.1, 1.25, 1.5)


def crossfit_coverage(model, val_rows, n=200, seed=0):
    """Cross-fitted coverage of 50/80/95% intervals for severity and log-duration on validation onsets."""
    rng = np.random.default_rng(seed)
    ev = val_rows[val_rows.event_type != "discontinuation"]
    nets = np.unique(ev.scenario_id)
    half = set(rng.choice(nets, len(nets) // 2, replace=False))
    A = ev[ev.scenario_id.isin(half)]; B = ev[~ev.scenario_id.isin(half)]
    res = {}
    for spread in GRID:
        cov = {"severity": [], "log_duration": []}
        for fit_r, ev_r in ((A, B), (B, A)):
            m = copy.deepcopy(model)
            m.fit_residual_pool(fit_r)
            m.spread = spread
            one = ev_r.sort_values("w").drop_duplicates("onset_key", keep="last")   # one prediction row per onset
            S = m.sample(one, n, rng)
            for name in cov:
                cov[name].append(coverage_from_samples(one[name].to_numpy(), S, name, len(one), n))
        res[spread] = {name: {lvl: float(np.mean([c[lvl] for c in v])) for lvl in v[0]} for name, v in cov.items()}
    return res


def choose_spread(cov_by_spread, tol=0.03):
    c1 = cov_by_spread[1.0]
    if all(abs(c1[name][0.8] - 0.8) <= tol for name in c1):
        return 1.0
    return min(cov_by_spread, key=lambda s: sum(abs(cov_by_spread[s][name][0.8] - 0.8) for name in cov_by_spread[s]))
