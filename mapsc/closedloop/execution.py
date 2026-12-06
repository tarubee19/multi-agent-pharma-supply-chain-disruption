"""
Phase 6 - execution of a committed decision log through the UNCHANGED v1 simulator hook.

Each log entry = dict(day, m (P) or None, sigma (L) or None, held (L bool)). At hook day d the entry in force is the
latest one with entry.day <= d. Its targets are phased in over the Phase 5 ramps (4 weeks) from the share / stock
multiplier that was ACTUALLY executed when the entry took effect (not from the contract share0), so a later decision
starts from the real current state. Between decisions the executed recourse is the Phase 5 rule RR.

The policy also records every hook snapshot (pre-action) and every executed action: this is the 'executed simulator
actions' part of the decision log. Before the first entry it returns the simulator's own state unchanged.
"""
from __future__ import annotations

import numpy as np

from ..prescribe.milp import BUILD_RAMP_WEEKS, SHARE_RAMP_WEEKS
from ..prescribe.policies import SUSPECT_EXTRA_DAYS
from ..sim import economics as eco_mod


class LogPolicy:
    def __init__(self, twin, t0, W, log, kcap, recourse="rr"):
        self.t0, self.end = t0, t0 + 7 * W
        LK, P = twin["links"], twin["products"]
        self.lp = np.array([L["product"] for L in LK]); self.nP = len(P)
        self.share0 = np.array([L["share0"] for L in LK])
        base = np.array([p["base_demand"] for p in P])
        self.ref = np.maximum(self.share0 * base[self.lp], 1e-9)
        Rv = np.array([p["review_period"] for p in P])
        self.normal_cover = np.array([L["transit_days"] + 3 + L["qc_days"] for L in LK]) + Rv[self.lp]
        self.kcap = np.asarray(kcap, float)
        self.price = eco_mod.economics(twin)["unit_price"]
        self.log = sorted(log, key=lambda e: e["day"])
        self.recourse = recourse
        self.origin, self.snap, self.act, self.rr = {}, {}, {}, []

    def _entry(self, d):
        e = None
        for x in self.log:
            if x["day"] <= d:
                e = x
        return e

    def __call__(self, obs):
        t = obs["t"]
        self.snap[t] = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs.items()}
        share = obs["share"].copy(); sm = obs["stock_mult"].copy()
        if t < self.t0 or t >= self.end:
            if t >= self.end:
                sm = np.ones(self.nP)
            self.act[t] = dict(share=share, stock_mult=sm)
            return self.act[t]
        e = self._entry(t)
        held = np.zeros(len(share), bool)
        if e is not None:
            if e["day"] not in self.origin:
                self.origin[e["day"]] = (obs["share"].copy(), obs["stock_mult"].copy())
            s0, m0 = self.origin[e["day"]]
            k = (t - e["day"]) // 7 + 1
            if e.get("m") is not None:
                sm = m0 + (np.asarray(e["m"]) - m0) * min(1.0, k / BUILD_RAMP_WEEKS)
            if e.get("sigma") is not None:
                share = s0 + (np.asarray(e["sigma"]) - s0) * min(1.0, k / SHARE_RAMP_WEEKS)
            held = np.asarray(e.get("held", held), bool)
        if self.recourse in ("rr", "greedy"):
            cover = obs["outstanding"] / self.ref
            suspect = (cover > self.normal_cover + SUSPECT_EXTRA_DAYS) | ~obs["active"]
            for p in range(self.nP):
                ls = np.where(self.lp == p)[0]
                if not suspect[ls].any():
                    continue
                ok = ls[~suspect[ls] & ~held[ls]]
                if len(ok) == 0:
                    ok = ls[~suspect[ls]]
                if len(ok) == 0:
                    if self.recourse == "rr":
                        sm[p] = max(sm[p], 2.0)
                    continue
                new = np.zeros(len(share))
                if self.recourse == "greedy":
                    new[ok[np.argmin(self.price[ok])]] = 1.0
                else:
                    new[ok] = self.kcap[ok] / self.kcap[ok].sum()
                share[ls] = new[ls]
                self.rr.append((t, p, [int(x) for x in ls[suspect[ls]]]))
        self.act[t] = dict(share=share.copy(), stock_mult=np.asarray(sm, float).copy())
        return self.act[t]
