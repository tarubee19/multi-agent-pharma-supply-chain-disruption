"""
Phase 5 - execution of plans in the UNCHANGED v1 simulator through its weekly buyer-policy hook.

A policy sees only the simulator's observable `obs` (t, outstanding per link, inventory, shares, active lines,
stock multiplier) and fixed twin parameters. Before the decision day t it returns the default buyer's own state
unchanged (provably identical to no policy: tested). From t:
    first stage   stock_mult[p] = m_p,  share = sigma  (when given)
    recourse RR   suspect link (outstanding cover > normal cover + 21 d, or inactive) -> share 0, its share moves to
                  non-suspect, non-held active links in proportion to capacity; all links of p suspect -> emergency
                  stock_mult >= 2
    recourse 'greedy' (v1 paper style)  -> all of p's share to the cheapest non-suspect active link
"""
from __future__ import annotations

import numpy as np

from ..sim import economics as eco_mod
from .milp import BUILD_RAMP_WEEKS, SHARE_RAMP_WEEKS

SUSPECT_EXTRA_DAYS = 21


class PlanPolicy:
    def __init__(self, twin, t, W, m=None, sigma=None, recourse="rr", held=(), links=None):
        self.t, self.end = t, t + 7 * W
        LK, P = twin["links"], twin["products"]
        self.lp = np.array([L["product"] for L in LK]); self.nP = len(P)
        self.share0 = np.array([L["share0"] for L in LK])
        base = np.array([p["base_demand"] for p in P])
        self.ref = np.maximum(self.share0 * base[self.lp], 1e-9)
        Rv = np.array([p["review_period"] for p in P])
        self.normal_cover = np.array([L["transit_days"] + 3 + L["qc_days"] for L in LK]) + Rv[self.lp]
        self.kcap = np.array(links.Kcap) if links is not None else self.share0
        self.held = np.array([bool(links.held.iat[i]) for i in range(len(LK))]) if links is not None else np.zeros(len(LK), bool)
        self.price = eco_mod.economics(twin)["unit_price"]
        self.m = None if m is None else np.asarray(m, float)
        self.sigma = None if sigma is None else np.asarray(sigma, float)
        self.recourse = recourse
        self.log = []

    def __call__(self, obs):
        t = obs["t"]
        share = obs["share"].copy(); sm = obs["stock_mult"].copy()
        if t < self.t or t >= self.end:
            if t >= self.end:
                sm = np.ones(self.nP)
            return dict(share=share, stock_mult=sm)
        if self.m is not None:                                      # stock build ramped over BUILD_RAMP_WEEKS (as planned)
            k = (t - self.t) // 7 + 1
            sm = 1.0 + (self.m - 1.0) * min(1.0, k / BUILD_RAMP_WEEKS)
        if self.sigma is not None:                                  # share change phased in over SHARE_RAMP_WEEKS (as planned)
            k = (t - self.t) // 7 + 1
            share = self.share0 + (self.sigma - self.share0) * min(1.0, k / SHARE_RAMP_WEEKS)
        if self.recourse in ("rr", "greedy"):
            cover = obs["outstanding"] / self.ref
            suspect = (cover > self.normal_cover + SUSPECT_EXTRA_DAYS) | ~obs["active"]
            for p in range(self.nP):
                ls = np.where(self.lp == p)[0]
                if not suspect[ls].any():
                    continue
                ok = ls[~suspect[ls] & ~self.held[ls]]
                if len(ok) == 0:
                    ok = ls[~suspect[ls]]
                if len(ok) == 0:                                    # every source impaired: emergency stock
                    if self.recourse == "rr":
                        sm[p] = max(sm[p], 2.0)
                    continue
                new = np.zeros(len(share))
                if self.recourse == "greedy":
                    new[ok[np.argmin(self.price[ok])]] = 1.0
                else:
                    new[ok] = self.kcap[ok] / self.kcap[ok].sum()
                share[ls] = new[ls]
                self.log.append((t, p, [int(x) for x in ls[suspect[ls]]]))
        return dict(share=share, stock_mult=sm)
