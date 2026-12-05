"""
Phase 5 - ORACLE (evaluation only; reads hidden truth). Never imported by operational code (tests enforce this).

The oracle plans with ONE scenario equal to the true future: the actual v2 supply events starting in (t, t + 7W]
with their true parameters (regional events applied to every node of the region, as in the simulator).
"""
from __future__ import annotations

import numpy as np

from . import data as D
from .evaluation import truth_world


def oracle_pdata(pdata, twin, split, i, t, sc2=None):
    sc2 = sc2 or truth_world(split, i)
    # every true supply event that affects the window: future onsets AND events already running at t (exact truth,
    # so the 'ongoing' heuristic used by operational methods is switched off for the oracle)
    evs = [dict(e) for e in sc2["events"] if e.get("category") == "supply" and e["start"] <= t + 7 * pdata.W
           and (e.get("end") is None or e["end"] > t)]
    pdata.links = pdata.links.assign(down=False)
    A, lead = D.scenario_availability(pdata, twin, None, t, sim_events=evs)
    first = min((e["start"] for e in evs if e["start"] > t), default=None)
    pdata.scen_ids = ["ORACLE"]; pdata.weights = np.array([1.0])
    pdata.A, pdata.lead = A[None], lead[None]
    pdata.tau = np.array([pdata.W if first is None else min(pdata.W, (first - t) // 7 + D.DETECT_WEEKS)])
    return pdata
