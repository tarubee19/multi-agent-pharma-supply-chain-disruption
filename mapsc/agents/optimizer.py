"""
Agent 5 - Global Optimisation Agent.

Decides weekly replacement volumes x[p, m, w] from alternative sites over the next H weeks.

Planning model (same for every method, only the solution procedure differs):
    stock flow   inv[p,w] = inv[p,w-1] + sum_m a[p,m] * x[p,m,w] - gap[p,w] + u[p,w]     (u = shortage, inv >= 0)
    capacity     sum_p x[p,m,w] <= 7 * spare[m]                       (one spare pool per site, SHARED by medicines)
    lead time    x[p,m,w] = 0 for w < lead[p,m]                        (transit + QC release + qualification)
    setup        x[p,m,w] <= M * y[p,m],  y binary, fixed cost F for a technology transfer
    objective    sum price_alt * a * x + F * y + E_k[ (penalty + price) * u_k + holding * inv_k ]
Methods:
    greedy      the paper's sequential product-supplier selection by marginal loss reduction (point estimate)
    milp        global mixed-integer optimum for the point (median) scenario
    stochastic  two-stage-free robust plan: one order plan x, y minimising EXPECTED cost over the diagnosis scenarios
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ..planning import EMERGENCY_PREMIUM, H_WEEKS, HOLD_WEEK, REGION_MID, setup_cost


def _params(inst, knowledge, avail):
    o = inst.obs
    pairs = [(p, m) for (p, m), v in knowledge["eligible"].items() if v is not None]
    lead = {k: int(np.ceil((o["dec_days"] + o["transit"][k[1]] + o["qc"][k[0]] + knowledge["eligible"][k]["qual_days"]) / 7)) for k in pairs}
    price = {k: o["price"][k[0]] * EMERGENCY_PREMIUM * REGION_MID[o["site_region"][k[1]]] for k in pairs}
    F = {k: setup_cost(o, k[0]) if knowledge["eligible"][k]["setup"] else 0.0 for k in pairs}
    a = {k: (avail or {}).get(k, 1.0) for k in pairs}
    inv0 = {p: max(o["inventory"][p] - 0.5 * o["safety_days"][p] * o["demand"][p], 0.0) for p in inst.products}
    cap = {m: 7 * o["declared_spare"][m] for m in inst.sites}
    return pairs, lead, price, F, a, inv0, cap


def plan_cost(inst, plan, gaps, probs, knowledge, avail):
    """expected planning cost of a plan under the planning model (used by greedy and for reporting)"""
    o = inst.obs; pairs, lead, price, F, a, inv0, cap = _params(inst, knowledge, avail)
    c = sum(F[k] for k in plan if np.sum(plan[k]) > 0 and k in F)
    c += sum(price[k] * a[k] * np.sum(plan[k]) for k in plan if k in price)
    for g, pr in zip(gaps, probs):
        for i, p in enumerate(inst.products):
            inv = inv0[p]
            for w in range(H_WEEKS):
                inv += sum(a[k] * plan[k][w] for k in plan if k[0] == p and k in a) - g[i, w]
                if inv < 0:
                    c += pr * (o["penalty"][p] + o["price"][p]) * (-inv); inv = 0.0
                else:
                    c += pr * HOLD_WEEK * o["price"][p] * inv
    return c


def greedy(inst, gaps, probs, knowledge, avail=None):
    """Paper-style greedy: repeatedly pick the (medicine, site) pair with the largest marginal loss reduction,
    give it as much of the remaining gap as the site's remaining capacity allows, update, repeat."""
    o = inst.obs; pairs, lead, price, F, a, inv0, cap = _params(inst, knowledge, avail)
    g = sum(pr * x for x, pr in zip(gaps, probs))                 # point estimate (expected gap)
    net = np.zeros_like(g)
    for i, p in enumerate(inst.products):                          # stock covers the earliest weeks first
        inv = inv0[p]
        for w in range(H_WEEKS):
            use = min(inv, g[i, w]); inv -= use; net[i, w] = g[i, w] - use
    rem_cap = {m: np.full(H_WEEKS, cap[m]) for m in inst.sites}
    plan, used = {}, set()
    while True:
        best, best_val, best_q = None, 0.0, None
        for k in pairs:
            if k in used:
                continue
            i = inst.products.index(k[0]); q = np.zeros(H_WEEKS)
            for w in range(lead[k], H_WEEKS):
                q[w] = min(net[i, w] / max(a[k], 1e-6), rem_cap[k[1]][w])
            val = float((a[k] * q * (o["penalty"][k[0]] + o["price"][k[0]])).sum() - price[k] * a[k] * q.sum() - F[k])
            if val > best_val:
                best, best_val, best_q = k, val, q
        if best is None:
            break
        used.add(best); plan[best] = best_q
        i = inst.products.index(best[0])
        net[i] -= a[best] * best_q; rem_cap[best[1]] -= best_q
    return plan


def milp_plan(inst, gaps, probs, knowledge, avail=None, time_limit=20):
    o = inst.obs; pairs, lead, price, F, a, inv0, cap = _params(inst, knowledge, avail)
    P, H, K = inst.products, H_WEEKS, len(gaps)
    if not pairs:
        return {}
    xi = {}
    for k in pairs:
        for w in range(lead[k], H):
            xi[(k, w)] = len(xi)
    nx = len(xi)
    setup_pairs = [k for k in pairs if F[k] > 0]
    yi = {k: nx + j for j, k in enumerate(setup_pairs)}
    base = nx + len(yi)
    ii = {(p, w, s): base + (s * len(P) + P.index(p)) * H + w for p in P for w in range(H) for s in range(K)}
    ui = {(p, w, s): base + K * len(P) * H + (s * len(P) + P.index(p)) * H + w for p in P for w in range(H) for s in range(K)}
    n = base + 2 * K * len(P) * H
    c = np.zeros(n)
    for (k, w), j in xi.items():
        c[j] = price[k] * a[k]
    for k, j in yi.items():
        c[j] = F[k]
    for (p, w, s), j in ii.items():
        c[j] = probs[s] * HOLD_WEEK * o["price"][p]
    for (p, w, s), j in ui.items():
        c[j] = probs[s] * (o["penalty"][p] + o["price"][p])
    rows, lo, hi = [], [], []
    A = lil_matrix((K * len(P) * H + len(inst.sites) * H + nx, n))
    r = 0
    for s in range(K):                                             # stock flow per scenario
        for i, p in enumerate(P):
            for w in range(H):
                A[r, ii[(p, w, s)]] = 1.0
                if w > 0:
                    A[r, ii[(p, w - 1, s)]] = -1.0
                for k in pairs:
                    if k[0] == p and (k, w) in xi:
                        A[r, xi[(k, w)]] = -a[k]
                A[r, ui[(p, w, s)]] = -1.0
                rhs = -gaps[s][i, w] + (inv0[p] if w == 0 else 0.0)
                lo.append(rhs); hi.append(rhs); r += 1
    for m in inst.sites:                                           # shared site capacity
        for w in range(H):
            any_ = False
            for k in pairs:
                if k[1] == m and (k, w) in xi:
                    A[r, xi[(k, w)]] = 1.0; any_ = True
            lo.append(-np.inf); hi.append(cap[m]); r += 1
    for (k, w), j in xi.items():                                    # setup linking x <= M y
        if k in yi:
            A[r, j] = 1.0; A[r, yi[k]] = -cap[k[1]]
            lo.append(-np.inf); hi.append(0.0); r += 1
    A = A[:r].tocsr()
    integ = np.zeros(n); integ[list(yi.values())] = 1
    ub = np.full(n, np.inf); ub[list(yi.values())] = 1
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(np.zeros(n), ub),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
    if res.x is None:
        return greedy(inst, gaps, probs, knowledge, avail)
    plan = {}
    for (k, w), j in xi.items():
        if res.x[j] > 1e-6:
            plan.setdefault(k, np.zeros(H))[w] = res.x[j]
    return plan


class OptimizerAgent:
    def __init__(self, method="milp"):
        self.method = method

    def plan(self, inst, diag, knowledge, avail=None):
        t = time.time()
        if self.method == "greedy":
            p = greedy(inst, diag["gaps"], diag["probs"], knowledge, avail)
        elif self.method == "milp":
            mid = len(diag["gaps"]) // 2
            p = milp_plan(inst, [diag["gaps"][mid]], [1.0], knowledge, avail)
        elif self.method == "stochastic":
            p = milp_plan(inst, diag["gaps"], diag["probs"], knowledge, avail)
        else:
            p = {}
        return p, time.time() - t
