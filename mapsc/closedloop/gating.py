"""
Phase 6 - risk-triggered preventive preparation (design §8). Planning side; transparent, per product.

decompose(pdata, sol)   per-product expected shortage cost and preparation-related cost (holding, surge, sourcing
                        premium) of an LP solution, with the Phase 5 LP's own cost coefficients.
gate(...)               'always' | 'never' | 'prob' (theta on max F_30 of the product's suppliers, or an observed active
                        event) | 'conseq' (benefit >= kappa * incremental preparation cost).
"""
from __future__ import annotations

import numpy as np

from ..prescribe.milp import BACKLOG_HOLD_MULT, HOLD_YEAR


def decompose(pd_, sol):
    L = pd_.links; prod = L["product"].to_numpy(); nP = len(pd_.products)
    price = L.price.to_numpy(); share0 = L.share0.to_numpy()
    cbar = np.zeros(nP); np.add.at(cbar, prod, share0 * price)
    prem_unit = price - cbar[prod]
    h = HOLD_YEAR * pd_.price / 52.0
    w = pd_.weights
    u = np.einsum("s,spw->p", w, sol["u"]); I = np.einsum("s,spw->p", w, sol["I"])
    o = np.einsum("s,slw->l", w, sol["o"]); g = np.einsum("s,slw->l", w, sol["g"])
    short = pd_.penalty * u
    prep = h * I
    lk = prem_unit * o + L.prem.to_numpy() * price * g
    np.add.at(prep, prod, lk)
    return dict(shortage=short, prep=prep, unmet=u)


def gate(policy, pd_, sp, noprep=None, risk=None, active_nodes=(), theta=0.1, kappa=2.0):
    """Returns (prepare mask over products, details). sp / noprep: milp SPResult with .sol."""
    L = pd_.links; prod = L["product"].to_numpy(); nP = len(pd_.products)
    if policy in ("none", "always"):
        return np.ones(nP, bool), {}
    if policy == "never":
        return np.zeros(nP, bool), {}
    if policy == "prob":
        risk = risk or {}
        mx = np.zeros(nP); hit = np.zeros(nP, bool)
        for j in range(len(L)):
            p = prod[j]
            for n in (L.mfr.iat[j], L.api.iat[j]):
                mx[p] = max(mx[p], risk.get(n, 0.0))
                hit[p] |= n in set(active_nodes)
        return (mx >= theta) | hit, dict(max_F30=mx.round(4).tolist(), active=hit.tolist())
    if policy == "conseq":
        a, b = decompose(pd_, sp.sol), decompose(pd_, noprep.sol)
        benefit = b["shortage"] - a["shortage"]
        cost = np.maximum(a["prep"] - b["prep"], 0.0)
        prep = (benefit > 0) & (benefit >= kappa * np.maximum(cost, 1e-9))
        return prep, dict(benefit=benefit.round(1).tolist(), prep_cost=cost.round(1).tolist())
    raise ValueError(policy)


def combine(prep, pd_, m, sigma):
    """First stage executed after gating: prepared products keep the SP decision, others keep m = 1, current shares."""
    prod = pd_.links["product"].to_numpy()
    m2 = np.where(prep, m, 1.0)
    s2 = np.where(prep[prod], sigma, pd_.links.share0.to_numpy())
    return m2, s2
