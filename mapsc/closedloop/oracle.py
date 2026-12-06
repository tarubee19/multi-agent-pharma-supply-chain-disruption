"""
Phase 6 - closed-loop ORACLE scenario provider (EVALUATION ONLY: reads hidden truth through World; never imported by
planning modules - tested). At each replan it replaces the scenario set with ONE scenario: every true supply event that
affects the window (true onset, severity, end) and the true demand multiplier.
"""
from __future__ import annotations

import copy

import numpy as np

from ..prescribe import data as D  # noqa: F401
from .scenarios import availability


def oracle_attach(pdata, twin, world, inactive_links, dm=None):
    pd_ = copy.copy(pdata)
    t, Wn = pd_.t, pd_.W
    evs = [dict(e) for e in world.sc["events"] if e.get("category") == "supply" and e["start"] <= t + 7 * Wn
           and (e.get("end") is None or e["end"] > t)]
    evs += [dict(type="discontinuation", category="supply", tier="product_line", node=f"LINK-{int(l)}", start=t - 1, end=None)
            for l in inactive_links]
    pd_.links = pd_.links.assign(down=pd_.links.down)
    A, lead = availability(pd_, twin, evs)
    if dm is not None:                                                   # true demand path
        T = dm.shape[1]
        fut = np.array([[dm[p, min(T - 1, t + 7 * w):min(T, t + 7 * w + 7)].mean() for w in range(Wn)] for p in range(dm.shape[0])])
        rec = dm[:, max(0, t - 28):t].mean(1)
        pd_.demand = pd_.demand * fut / np.maximum(rec[:, None], 1e-9)
    pd_.scen_ids, pd_.weights = ["ORACLE"], np.array([1.0])
    pd_.A, pd_.lead, pd_.tau = A[None], lead[None], np.array([Wn])
    return pd_, dict(n_scen=1, n_branches=1, mass_disruptive=None, weight_sum=1.0, weight_min=1.0,
                     exp_avail_loss=float(1 - A.mean()))
