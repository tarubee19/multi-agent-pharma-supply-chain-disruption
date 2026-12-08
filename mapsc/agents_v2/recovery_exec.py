"""
Phase 7R - week-by-week execution of authorised decisions through the UNCHANGED v1 simulator hook.

The simulator exposes exactly two buyer levers at each weekly hook: the sourcing shares (per link) and the stock
multiplier m (per product; the simulator clips it to [1, 3]) on the buyer's order-up-to level. Everything else -
supplier capacity, surge ramps, API supply, quality rejects, batch release, transit, the buyer's daily ordering rule,
order caps and inactive lines - is the simulator's own physics. This policy never copies planned quantities into the
world: it applies the authorised lever schedule and the physics decides what is produced, shipped, received and
dispensed.

Log entries (appended only by the gateways):
    kind="recovery"      dict(day, shares (L, W), m (P, W), plan_hash): authorised Workflow B schedule; week index
                         (t - day) // 7; a later recovery entry supersedes an earlier one; kind="recovery_end" stops it.
    kind="preparedness"  dict(day, until, m={p: level} | share={l: value}): a COMPLETED human action (Workflow A).
Outside an active recovery schedule the default v1 buyer runs, plus any active confirmed preparedness levels.
"""
from __future__ import annotations

import numpy as np


class RecoveryPolicy:
    def __init__(self, twin, t0, W, log):
        self.t0, self.end = t0, t0 + 7 * W
        LK, P = twin["links"], twin["products"]
        self.lp = np.array([L["product"] for L in LK]); self.nP = len(P)
        self.log = sorted(log, key=lambda e: e["day"])
        self.snap, self.act, self.used = {}, {}, {}

    def _recovery(self, t):
        e = None
        for x in self.log:
            if x["day"] <= t and x["kind"] in ("recovery", "recovery_end"):
                e = x
        if e is None or e["kind"] == "recovery_end":
            return None, None
        w = (t - e["day"]) // 7
        return (e, w) if w < e["shares"].shape[1] else (None, None)

    def __call__(self, obs):
        t = obs["t"]
        self.snap[t] = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs.items()}
        share = obs["share"].copy(); sm = obs["stock_mult"].copy()
        if t < self.t0 or t >= self.end:
            if t >= self.end:
                sm = np.ones(self.nP)
            self.act[t] = dict(share=share, stock_mult=sm)
            return self.act[t]
        sm = np.ones(self.nP)                                              # default buyer level unless an active decision says otherwise
        floor = np.ones(self.nP)
        for x in self.log:                                               # confirmed preparedness (active window only)
            if x["kind"] != "preparedness" or x["day"] > t or t >= x.get("until", 10 ** 9):
                continue
            for p, v in x.get("m", {}).items():
                floor[int(p)] = max(floor[int(p)], float(v))
            for l, v in x.get("share", {}).items():
                ls = np.asarray(x["share_links"]); others = ls[ls != int(l)]
                rest = share[others].sum()
                share[others] = share[others] / rest * (1 - v) if rest > 1e-9 else (1 - v) / max(len(others), 1)
                share[int(l)] = v
        sm = np.maximum(sm, floor)
        e, w = self._recovery(t)
        if e is not None:
            sh = e["shares"][:, w]; mw = np.asarray(e["m"][:, w], float)
            for p in range(self.nP):
                ls = np.where(self.lp == p)[0]
                if np.isfinite(sh[ls]).all() and sh[ls].sum() > 1e-9:
                    share[ls] = sh[ls] / sh[ls].sum()
                if np.isfinite(mw[p]):
                    sm[p] = max(mw[p], floor[p])
            self.used[t] = dict(entry_day=e["day"], week=int(w))
        self.act[t] = dict(share=share.copy(), stock_mult=np.asarray(sm, float).copy())
        return self.act[t]


def schedule(plan, nP_links_prod, scope=None):
    """Executable lever schedule of a RecoveryPlan: shares (L, W) = planned order split per product (current split kept
    where a product orders nothing), m (P, W) = planned inventory position / S_base clipped to [1, 3]. Products outside
    `scope` get NaN = no override (the default buyer keeps control of them)."""
    prod, share_now = nP_links_prod
    o = plan.expected("orders"); ip = plan.expected("ip")
    L, W = o.shape; P = ip.shape[0]
    sh = np.zeros((L, W)); m = np.ones((P, W))
    for w in range(W):
        for p in range(P):
            ls = np.where(prod == p)[0]
            tot = o[ls, w].sum()
            sh[ls, w] = o[ls, w] / tot if tot > 1e-9 else share_now[ls]
            m[p, w] = float(np.clip(ip[p, w] / max(plan.S_base[p], 1e-9), 1.0, 3.0))
    if scope is not None:
        out = np.array([p not in set(scope) for p in range(P)])
        m[out] = np.nan
        sh[out[prod]] = np.nan
    return sh, m
