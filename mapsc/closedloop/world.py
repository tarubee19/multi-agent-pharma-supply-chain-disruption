"""
Phase 6 - the physical world (EVALUATION SIDE: holds hidden truth; never imported by planning modules).

World wraps one truth network (Phase 2 `sample_v2`) and the UNCHANGED v1 simulator:
    out = world.run(policy)            # executes every committed decision through pharmasim.simulate
    obs = world.observe(out, t, snap)  # buyer-observable information for days < t (+ hook snapshot at t)

Observation layer = the v1 one (mapsc/sim/generate.py): per-link data-feed gaps, product gaps, 1 % inventory and 2 %
demand noise (scaled by the network's noise_mult). Gap masks and noise are drawn ONCE per world from a seed that depends
only on the network, so the observed value of day d does not depend on the policy or on when it is read.
"""
from __future__ import annotations

import numpy as np

from ..prescribe import evaluation as EV
from ..sim2.health import v2_seed


class World:
    def __init__(self, split, i, stress_t=None, gap_mult=1.0, noise_mult=1.0):
        sc = EV.truth_world(split, i)
        if stress_t is not None:                               # unexpected severity / duration (Phase 5 stress world)
            sc = EV.stress_world(sc, stress_t)
        self.sc, self.split, self.i = sc, split, i
        T = sc["T"]; nL, nP = len(sc["links"]), len(sc["products"])
        rng = np.random.default_rng(v2_seed(split, i) + 60601)
        nmul = sc.get("noise_mult", 1.0) * noise_mult
        self.gap = np.zeros((nL, T), bool)
        for l in range(nL):
            for _ in range(rng.poisson(1.5 * nmul * gap_mult * T / 365)):
                s = int(rng.integers(0, T)); self.gap[l, s:s + int(rng.integers(1, 11))] = True
        self.pgap = np.zeros((nP, T), bool)
        for p in range(nP):
            for _ in range(rng.poisson(0.8 * nmul * gap_mult * T / 365)):
                s = int(rng.integers(0, T)); self.pgap[p, s:s + int(rng.integers(1, 6))] = True
        self.e_inv = rng.normal(0, 0.01 * nmul, (nP, T))
        self.e_dem = rng.normal(0, 0.02 * nmul, (nP, T))
        self.n_runs = 0

    def run(self, policy=None):
        self.n_runs += 1
        return EV.run(self.sc, policy)

    def observe(self, out, t, snapshot=None):
        """Observable information available at decision day t: daily series for days < t only."""
        L, P = out["link"], out["product"]

        def o(x, mask, e=None):
            y = x[:, :t].astype(np.float64)
            if e is not None:
                y = y * (1 + e[:, :t])
            y = np.maximum(y, 0.0)
            y[mask[:, :t]] = np.nan
            return y
        return dict(t=t,
                    orders=o(L["orders"], self.gap), receipts=o(L["receipts"], self.gap),
                    outstanding=o(L["outstanding"], self.gap),
                    inventory=o(P["inventory"], self.pgap, self.e_inv), demand=o(P["demand"], self.pgap, self.e_dem),
                    snapshot=None if snapshot is None else {k: (np.array(v, copy=True) if hasattr(v, "__len__") else v)
                                                            for k, v in snapshot.items()})

    def window_cost(self, out, t, W):
        return EV.window_cost(self.sc, out, t, W)

    def demand_mult(self):                                     # oracle only
        return self.run(None)["demand_mult"]
