"""
Phase 6 - re-optimisation from the ACTUAL current state (design §7). Planning side.

make_pdata(state, twin, diag)  Phase 5 `data.build` on the current state (inventory, placed orders + pipeline, demand
                               rate, Little's-law lead, holds at t), then re-based: the ramp origin / hold bound share0
                               := currently executed share (contract capacity Kcap unchanged), inactive lines down.
solve(pdata, lam, alpha)       Phase 5 LP unchanged (objective, constraints, solver settings).
"""
from __future__ import annotations

import numpy as np

from ..prescribe import data as D
from ..prescribe import milp


def make_pdata(state, twin, diag, W=D.W):
    held = set(state.known["held"])
    pd_ = D.build(twin, state.t, state.state_tuple(), held=held, down=(), W_=W)
    L = pd_.links.copy()
    L["share0_contract"] = L.share0
    cur = np.asarray(state.known["share"], float)
    act = np.asarray(state.known["active"], bool)
    prod = L["product"].to_numpy()
    s = np.where(act, np.clip(cur, 0, None), 0.0)
    tot = np.bincount(prod, weights=s, minlength=len(pd_.products))
    base = L.share0.to_numpy()
    L["share0"] = np.where(tot[prod] > 1e-9, s / np.maximum(tot[prod], 1e-9), base)
    L["down"] = ~act
    pd_.links = L
    pd_.meta = dict(pd_.meta, inactive=[int(x) for x in np.where(~act)[0]])
    return pd_


def solve(pdata, lam=0.0, alpha=0.9, fixed=None):
    return milp.solve(pdata, lam=lam, alpha=alpha, fixed=fixed)
