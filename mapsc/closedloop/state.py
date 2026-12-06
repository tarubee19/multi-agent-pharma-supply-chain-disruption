"""
Phase 6 - rolling supply-chain state snapshot at decision day t (design §4). Planning side: observable inputs only.

Provenance classes
    known       buyer's own books at t (hook snapshot), committed decisions, holds and event reports observed by t
    hist        daily observed series for days < t (orders/receipts/outstanding per link, inventory/demand per product)
    estimated   demand rate, effective lead (Little's law), current capacity loss per affected node (diagnosis)
    unknown     residual duration / final severity of active events, future events (names only: they exist as
                distributions in the scenario set, never as values)
    assumptions scenario ids / weights / diagnosis branches used by the plan made at t
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..prescribe import data as D
from .diagnosis import observed_events


@dataclass
class StateSnapshot:
    t: int
    known: dict
    hist: dict
    estimated: dict = field(default_factory=dict)
    unknown: list = field(default_factory=list)
    assumptions: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    unresolved_reports: list = field(default_factory=list)

    def state_tuple(self):
        """(inventory, demand rate, outstanding, outstanding 28-day mean) dicts in the Phase 5 `data.build` format."""
        return (self.known["inventory_d"], self.estimated["demand_d"], self.known["outstanding_d"], self.estimated["out28_d"])

    def digest(self):
        h = hashlib.sha256()
        for k in sorted(self.known):
            v = self.known[k]
            h.update(k.encode()); h.update(repr(v if not isinstance(v, np.ndarray) else np.round(np.asarray(v, float), 6).tolist()).encode())
        for k in sorted(self.hist):
            h.update(k.encode()); h.update(np.nan_to_num(np.round(self.hist[k], 4), nan=-1).tobytes())
        h.update(repr(self.events).encode())
        return h.hexdigest()[:16]


def build_state(obs, tables, twin, committed=()):
    """obs = World.observe(...) output (days < t + hook snapshot at t). tables = exogenous Phase 2 tables."""
    t = int(obs["t"]); snap = obs["snapshot"]
    nP, nL = len(twin["products"]), len(twin["links"])
    held = D.regulatory_holds(tables, t)
    events, unresolved = observed_events(tables, t, twin)
    inv = np.maximum(np.asarray(snap["inventory"], float), 0.0)
    outst = np.maximum(np.asarray(snap["outstanding"], float), 0.0)
    known = dict(inventory=inv, outstanding=outst, share=np.asarray(snap["share"], float),
                 stock_mult=np.asarray(snap["stock_mult"], float), active=np.asarray(snap["active"], bool),
                 held=sorted(held), committed=[dict(day=c["day"], m=None if c.get("m") is None else np.round(c["m"], 6).tolist(),
                                                    sigma=None if c.get("sigma") is None else np.round(c["sigma"], 6).tolist())
                                               for c in committed],
                 inventory_d={p: float(inv[p]) for p in range(nP)}, outstanding_d={l: float(outst[l]) for l in range(nL)})
    hist = {k: obs[k] for k in ("orders", "receipts", "outstanding", "inventory", "demand")}
    dem = {}
    for p in range(nP):
        x = obs["demand"][p, max(0, t - 28):t]
        if np.isfinite(x).any():
            dem[p] = float(np.nanmean(x))
    out28 = {}
    for l in range(nL):
        x = obs["outstanding"][l, max(0, t - 28):t]
        if np.isfinite(x).any():
            out28[l] = float(np.nanmean(x))
    est = dict(demand_d=dem, out28_d=out28)
    unknown = ["residual duration of active events", "final severity of active events", "future onsets (scenarios)"]
    return StateSnapshot(t=t, known=known, hist=hist, estimated=est, unknown=unknown, events=events, unresolved_reports=unresolved)
