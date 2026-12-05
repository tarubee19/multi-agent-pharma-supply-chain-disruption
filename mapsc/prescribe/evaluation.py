"""
Phase 5 - TRUTH evaluation (hidden ground truth; never imported by planning code).

truth_world(split, i)   the actual v2 network with its actual v2 events (same deterministic path as the dataset)
stress_world(sc2, t)    severity stress of the truth: future events (start > t) have floor x 0.5 and duration x 1.5
window_cost(...)        costs over (t, t + 7W] following v1 economics: price-mix premium vs the contracted mix,
                        surge premium, holding, shortage penalty; unmet / critical unmet / fill rates
"""
from __future__ import annotations

import copy

import numpy as np

from ..sim import economics as eco_mod
from ..sim import generate as g1
from ..sim import pharmasim as ps
from ..sim2.generate_v2 import SPLITS
from ..sim2.health import sample_v2, v2_seed


def truth_world(split, i):
    regime, _, knobs = SPLITS["full"][split]
    sc = ps.sample_scenario(g1.scenario_seed(split, i), regime)
    sc2, _ = sample_v2(sc, v2_seed(split, i), knobs)
    return sc2


def stress_world(sc2, t, floor_mult=0.5, dur_mult=1.5):
    sc = copy.deepcopy(sc2)
    for e in sc["events"]:
        if e.get("category") == "supply" and e["start"] > t:
            if "floor" in e:
                e["floor"] = float(e["floor"]) * floor_mult
            if e.get("end") is not None:
                e["end"] = int(e["start"] + round((e["end"] - e["start"]) * dur_mult))
    return sc


def run(sc, policy=None):
    return ps.simulate(sc, policy=policy)


def window_cost(sc, out, t, W):
    eco = eco_mod.economics(sc)
    sl = slice(t + 1, min(t + 1 + 7 * W, out["product"]["demand"].shape[1]))
    LK, P = sc["links"], sc["products"]
    lp = np.array([L["product"] for L in LK]); share0 = np.array([L["share0"] for L in LK])
    price = eco["unit_price"]; cbar = np.zeros(len(P)); np.add.at(cbar, lp, share0 * price)
    r = out["link"]["receipts"][:, sl]
    premium = float((r.sum(1) * (price - cbar[lp])).sum())
    purchase = float((r.sum(1) * price).sum())
    nb = r.shape[1] // eco_mod.SURGE_BLOCK
    rate = r[:, :nb * eco_mod.SURGE_BLOCK].reshape(r.shape[0], nb, eco_mod.SURGE_BLOCK).mean(2)
    excess = np.maximum(0.0, rate - eco_mod.SURGE_THRESHOLD * out["Kcap"][:, None]) * eco_mod.SURGE_BLOCK
    surge = float((excess * (price * eco["surge_premium"])[:, None]).sum())
    inv, un, dem = out["product"]["inventory"][:, sl], out["product"]["unmet"][:, sl], out["product"]["demand"][:, sl]
    hold = float((inv * eco["product_price"][:, None]).sum() * eco_mod.HOLD_RATE_YEAR / 365.0)
    short = float((un * eco["shortage_penalty"][:, None]).sum())
    crit = np.array([p["critical"] for p in P])
    return dict(total=premium + surge + hold + short, premium=premium, surge=surge, holding=hold, shortage=short, purchase=purchase,
                unmet_units=float(un.sum()), unmet_critical=float(un[crit].sum()) if crit.any() else 0.0,
                fill_rate=1 - float(un.sum()) / max(float(dem.sum()), 1e-9),
                critical_fill_rate=1 - float(un[crit].sum()) / max(float(dem[crit].sum()), 1e-9) if crit.any() else 1.0,
                stockout_product_days=int((un > 1e-9).sum()), critical_stockout_days=int((un[crit] > 1e-9).sum()) if crit.any() else 0,
                end_inventory_value=float((inv[:, -1] * eco["product_price"]).sum()))
