"""
Phase 5 - two-stage stochastic MILP (docs/v2/PHASE5_DESIGN.md §2), solved with HiGHS (scipy.optimize.milp).

First stage (shared by all scenarios): z[p,k] (stock multiplier level, binary, one per product), sigma[l] (shares).
Second stage per scenario s: orders o, normal shipments y, surge shipments g, backlog b, inventory I, unmet u.
Non-anticipativity: for w < tau_s orders follow the first-stage rule o = sigma * d, plus at w = 0 the order-up-to
correction share0_l * max(0, M_k B_p - IP_p) for the chosen level k (IP = inventory + outstanding at t), as the v1 buyer.
Scenario cost C_s = sum (c_l - cbar_p) o + rho_l c_l g + 2 h_p b + h_p I + pen_p u   (price-mix premium on ORDERS,
surge premium, small backlog cost so suppliers ship as soon as capacity allows, holding, shortage). Objective = (1 - lam) E_pi[C] + lam * CVaR_alpha[C] (Rockafellar-Uryasev).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .data import M_LEVELS

HOLD_YEAR = 0.20
ORDER_CAP_WEEKS = 4.0          # recourse orders per week <= 4 weeks of demand (wholesaler order caps)
BACKLOG_HOLD_MULT = 2.0        # backlog cost = surge premium + 2 x holding per unit-week: like the physical supplier,
                               # the plan ships as soon as capacity allows (using surge capacity, at its premium)
SHARE_RAMP_WEEKS = 4           # order-share changes are phased in over 4 weeks (suppliers ramp; executed identically)
BUILD_RAMP_WEEKS = 4           # stock pre-orders are spread over 4 weeks (executed identically by policies.PlanPolicy)


@dataclass
class SPResult:
    m: np.ndarray               # (P,) chosen stock multipliers
    sigma: np.ndarray           # (L,) first-stage shares
    objective: float
    expected_cost: float
    cvar: float
    scen_cost: np.ndarray       # (S,)
    status: int
    message: str
    mip_gap: float
    runtime: float
    n_vars: int
    n_cons: int
    sol: dict


def solve(pd_, lam=0.0, alpha=0.9, fixed=None, time_limit=60.0, gap=5e-3, relax=False, discrete=False):
    """Default (continuous, design rev. 1): first-stage stock pre-order e_p in [0, (3 B_p - IP_p)+] -> pure LP, solved to
    proven optimality. discrete=True: original stock levels M_LEVELS as binaries (MILP), kept for comparison.
    fixed: optional dict(m=array(P), sigma=array(L)) -> evaluates a given first stage.
    relax: LP relaxation of the binaries (discrete mode only)."""
    t0 = time.time()
    Lk = pd_.links; nL, nP, W, S = len(Lk), len(pd_.products), pd_.W, len(pd_.weights)
    K = len(M_LEVELS) if discrete else 1
    prod = Lk["product"].to_numpy(); share0 = Lk.share0.to_numpy(); price = Lk.price.to_numpy()
    cbar = np.zeros(nP); np.add.at(cbar, prod, share0 * price)
    prem_unit = price - cbar[prod]
    Kw = 7 * Lk.Kcap.to_numpy(); Ks = Kw * Lk.surge_max.to_numpy()
    h = HOLD_YEAR * pd_.price / 52.0
    # ---------------- variable index ----------------
    nz = nP * K
    iz = lambda p, k: p * K + k
    isg = lambda l: nz + l
    ieta = nz + nL
    base = ieta + 1
    per = 4 * nL * W + 2 * nP * W + 1
    def io(s, l, w): return base + s * per + l * W + w
    def iy(s, l, w): return base + s * per + nL * W + l * W + w
    def ig(s, l, w): return base + s * per + 2 * nL * W + l * W + w
    def ib(s, l, w): return base + s * per + 3 * nL * W + l * W + w
    def iI(s, p, w): return base + s * per + 4 * nL * W + p * W + w
    def iu(s, p, w): return base + s * per + 4 * nL * W + nP * W + p * W + w
    def ixi(s): return base + s * per + 4 * nL * W + 2 * nP * W
    n = base + S * per
    lb = np.zeros(n); ub = np.full(n, np.inf); integ = np.zeros(n)
    IP = pd_.I0.copy(); np.add.at(IP, prod, pd_.outstanding)          # inventory position at t
    emax = np.maximum(0.0, M_LEVELS[-1] * pd_.base_stock - IP)
    if discrete:
        integ[:nz] = 0 if relax else 1; ub[:nz] = 1
    else:
        ub[:nz] = emax                                              # z[p,0] = e_p, continuous pre-order quantity
    ub[nz:nz + nL] = 1.0
    lb[ieta] = -np.inf
    # ---------------- objective ----------------
    c = np.zeros(n)
    sc_coef = []                                                # per-scenario cost coefficient lists (for C_s rows)
    for s in range(S):
        idx, val = [], []
        for l in range(nL):
            for w in range(W):
                idx += [io(s, l, w), ig(s, l, w), ib(s, l, w)]
                val += [prem_unit[l], Lk.prem.iat[l] * price[l], Lk.prem.iat[l] * price[l] + BACKLOG_HOLD_MULT * h[prod[l]]]
        for p in range(nP):
            for w in range(W):
                idx += [iI(s, p, w), iu(s, p, w)]
                val += [h[p], pd_.penalty[p]]
        sc_coef.append((np.array(idx), np.array(val)))
        c[idx] += (1 - lam) * pd_.weights[s] * np.array(val)
        c[ixi(s)] = lam * pd_.weights[s] / (1 - alpha)
    c[ieta] = lam
    # ---------------- bounds (capacity, order caps) ----------------
    for s in range(S):
        for l in range(nL):
            p = prod[l]
            for w in range(W):
                ub[iy(s, l, w)] = pd_.A[s, l, w] * Kw[l]
                ub[ig(s, l, w)] = pd_.A[s, l, w] * Ks[l]
                ub[io(s, l, w)] = ORDER_CAP_WEEKS * pd_.demand[p, w] + (pd_.base_stock[p] * M_LEVELS[-1] if w < BUILD_RAMP_WEEKS else 0)
    # ---------------- first-stage restrictions ----------------
    held = Lk.held.to_numpy(); down = Lk.down.to_numpy()
    for l in range(nL):                                             # no link may be given more share than its normal +
        p = prod[l]                                                 # surge capacity can ship (no phantom orders)
        ub[isg(l)] = min(1.0, max(share0[l], Kw[l] / max(pd_.demand[p].max(), 1e-9)))   # normal capacity only
        all_down = down[prod == p].all()
        if down[l] and not all_down:
            ub[isg(l)] = 0.0
        elif held[l]:
            ub[isg(l)] = min(ub[isg(l)], share0[l])
    for p in range(nP):                                             # admissibility repair: the shares of a product must be
        ls = np.where(prod == p)[0]                                 # able to sum to 1 (e.g. one supplier down, the other held)
        cap_rel = lambda l: min(1.0, max(share0[l], Kw[l] / max(pd_.demand[p].max(), 1e-9)))
        if sum(ub[isg(l)] for l in ls) < 1.0 - 1e-9:                # 1) a held supplier may absorb volume of a down one
            for l in ls:
                if held[l] and not down[l]:
                    ub[isg(l)] = cap_rel(l)
        if sum(ub[isg(l)] for l in ls) < 1.0 - 1e-9:                # 2) capacity bound cannot cover: any active link up to 1
            for l in ls:
                if not down[l] or down[ls].all():
                    ub[isg(l)] = 1.0
    if fixed is not None:
        for p in range(nP):
            if discrete:
                k = int(np.argmin(np.abs(np.array(M_LEVELS) - fixed["m"][p])))
                lb[iz(p, k)] = ub[iz(p, k)] = 1.0
                for kk in range(K):
                    if kk != k:
                        lb[iz(p, kk)] = ub[iz(p, kk)] = 0.0
            else:
                e = max(0.0, fixed["m"][p] * pd_.base_stock[p] - IP[p]) if "e" not in fixed else fixed["e"][p]
                lb[iz(p, 0)] = ub[iz(p, 0)] = min(e, emax[p])
        for l in range(nL):
            lb[isg(l)] = ub[isg(l)] = fixed["sigma"][l]
    # ---------------- constraints ----------------
    R, C, V, lo, hi = [], [], [], [], []
    r = 0

    def row(cols, vals, l_, h_):
        nonlocal r
        R.extend([r] * len(cols)); C.extend(cols); V.extend(vals); lo.append(l_); hi.append(h_); r += 1
    for p in range(nP):
        if discrete:
            row([iz(p, k) for k in range(K)], [1.0] * K, 1.0, 1.0)
        ls = np.where(prod == p)[0]
        row([isg(l) for l in ls], [1.0] * len(ls), 1.0, 1.0)
    build = np.array([[max(0.0, M_LEVELS[k] * pd_.base_stock[p] - IP[p]) for k in range(K)] for p in range(nP)]) if discrete \
        else np.ones((nP, 1))                                       # continuous: order = share0 * e_p
    pipe = np.zeros((nP, W))                                        # outstanding at t arrives spread over the lead
    for l in range(nL):
        Ld = max(1, int(Lk.lead.iat[l])); pipe[prod[l], :min(Ld, W)] += pd_.outstanding[l] / Ld
    for s in range(S):
        tau = int(pd_.tau[s])
        for l in range(nL):
            p = prod[l]
            for w in range(W):
                if w < tau:                                         # non-anticipativity: first-stage rule
                    rw = min(1.0, (w + 1) / SHARE_RAMP_WEEKS)      # share moves share0 -> sigma over 4 weeks
                    cols = [io(s, l, w), isg(l)]; vals = [1.0, -rw * pd_.demand[p, w]]
                    rhs = (1.0 - rw) * share0[l] * pd_.demand[p, w]
                    if w < BUILD_RAMP_WEEKS:                        # stock pre-order (order-up-to correction), spread
                        for k in range(K):
                            cols.append(iz(p, k)); vals.append(-share0[l] * build[p, k] / BUILD_RAMP_WEEKS)
                    row(cols, vals, rhs, rhs)
                # backlog
                cols = [ib(s, l, w), io(s, l, w), iy(s, l, w), ig(s, l, w)]; vals = [1.0, -1.0, 1.0, 1.0]
                if w > 0:
                    cols.append(ib(s, l, w - 1)); vals.append(-1.0)
                row(cols, vals, 0.0, 0.0)
        # inventory balance
        arr = {}
        for l in range(nL):
            for w in range(W):
                a = w + int(pd_.lead[s, l, w])
                if a < W:
                    arr.setdefault((prod[l], a), []).extend([iy(s, l, w), ig(s, l, w)])
        for p in range(nP):
            for w in range(W):
                cols = [iI(s, p, w), iu(s, p, w)]; vals = [1.0, -1.0]
                if w > 0:
                    cols.append(iI(s, p, w - 1)); vals.append(-1.0)
                for j in arr.get((p, w), []):
                    cols.append(j); vals.append(-1.0)
                rhs = pipe[p, w] - pd_.demand[p, w] + (pd_.I0[p] if w == 0 else 0.0)
                row(cols, vals, rhs, rhs)
        # CVaR: xi_s - C_s + eta >= 0
        if lam > 0:
            idx, val = sc_coef[s]
            row([ixi(s), ieta] + list(idx), [1.0, 1.0] + list(-val), 0.0, np.inf)
    if lam == 0:
        lb[ieta] = ub[ieta] = 0.0
        for s in range(S):
            ub[ixi(s)] = 0.0
    A = coo_matrix((V, (R, C)), shape=(r, n)).tocsr()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options=dict(time_limit=time_limit, mip_rel_gap=gap, presolve=True))
    rt = time.time() - t0
    if res.x is None:
        return SPResult(np.ones(nP), share0.copy(), np.nan, np.nan, np.nan, np.full(S, np.nan), int(res.status), str(res.message),
                        np.nan, rt, n, r, {})
    x = res.x
    zz = x[:nz].reshape(nP, K)
    if discrete:
        m = (zz @ np.array(M_LEVELS)) if relax else np.array(M_LEVELS)[zz.argmax(1)]
    else:                                                           # executable multiplier: S' = IP + e  ->  m = S'/B
        m = np.where(zz[:, 0] > 1e-6, np.maximum(1.0, (IP + zz[:, 0]) / np.maximum(pd_.base_stock, 1e-9)), 1.0)
    sig = x[nz:nz + nL]
    Cs = np.array([float(sc_coef[s][1] @ x[sc_coef[s][0]]) for s in range(S)])
    E = float(pd_.weights @ Cs)
    cv = cvar(Cs, pd_.weights, alpha)
    sol = dict(e=zz[:, 0] if not discrete else None, IP=IP, x=x, o=np.array([[[x[io(s, l, w)] for w in range(W)] for l in range(nL)] for s in range(S)]),
               y=np.array([[[x[iy(s, l, w)] for w in range(W)] for l in range(nL)] for s in range(S)]),
               g=np.array([[[x[ig(s, l, w)] for w in range(W)] for l in range(nL)] for s in range(S)]),
               I=np.array([[[x[iI(s, p, w)] for w in range(W)] for p in range(nP)] for s in range(S)]),
               u=np.array([[[x[iu(s, p, w)] for w in range(W)] for p in range(nP)] for s in range(S)]),
               eta=float(x[ieta]), xi=np.array([x[ixi(s)] for s in range(S)]), pipe=pipe, A=A, lo=np.array(lo), hi=np.array(hi))
    return SPResult(m, sig, float(res.fun), E, cv, Cs, int(res.status), str(res.message),
                    float(getattr(res, "mip_gap", np.nan) if getattr(res, "mip_gap", None) is not None else np.nan), rt, n, r, sol)


def cvar(costs, w, alpha):
    """Empirical CVaR_alpha of a discrete distribution (Rockafellar-Uryasev definition)."""
    costs = np.asarray(costs, float); w = np.asarray(w, float) / np.sum(w)
    o = np.argsort(costs); c, p = costs[o], w[o]
    var_idx = np.searchsorted(np.cumsum(p), alpha - 1e-12)
    var = c[min(var_idx, len(c) - 1)]
    return float(var + np.sum(p * np.maximum(c - var, 0.0)) / (1 - alpha))


def solve_rounded(pd_, lam=0.0, alpha=0.9, time_limit=60.0):          # discrete-mode heuristic (pilot comparison)
    """Fast heuristic: LP relaxation (a valid LOWER bound on the MILP optimum), round each product's fractional
    stock multiplier UP to the next level, keep the LP shares, then evaluate that first stage exactly (LP with fixed
    first stage = a feasible MILP solution, an UPPER bound). Reported gap = (upper - lower) / |upper|."""
    t0 = time.time()
    rl = solve(pd_, lam, alpha, relax=True, time_limit=time_limit, discrete=True)
    if not np.isfinite(rl.objective):
        return rl
    lev = np.array(M_LEVELS)
    m = np.array([lev[min(np.searchsorted(lev, x - 1e-6), len(lev) - 1)] for x in rl.m])
    rf = solve(pd_, lam, alpha, fixed=dict(m=m, sigma=rl.sigma), time_limit=time_limit, discrete=True)
    rf.mip_gap = float((rf.objective - rl.objective) / max(abs(rf.objective), 1e-9))
    rf.runtime = time.time() - t0
    rf.message = f"LP-relaxation + round-up; lower bound {rl.objective:.6g}; " + rf.message
    return rf
