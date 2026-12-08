"""
Phase 7R - confirmed-disruption recovery LP (Workflow B). Planning side: observable inputs only.

Reuses the Phase 5 network-wide formulation (same decision variables per link and week: orders o, normal shipments y,
surge shipments g, supplier backlog b; per product: inventory I, unmet u; same cost terms and coefficients: price-mix
premium on orders, surge premium, backlog and holding cost, critical-weighted shortage penalty) and the Phase 5/6
availability physics (`closedloop.scenarios.availability`, v1 capacity ODE with finished-goods / API buffers and the
quality-reject adapter). Phase 5 `milp.py` is NOT modified.

Differences from the Phase 5 programme, each one a documented correction found in the Phase 7R gap diagnosis
(docs/v2/PHASE7R_DESIGN.md §5):

C1  Outstanding orders are NOT a free pipeline. Phase 5 spread all outstanding orders over the lead time as certain
    arrivals ("pipe"), even at a supplier that is down. Here outstanding = estimated in-transit (recent receipt rate x
    transit days, observable) + supplier backlog B0; the backlog can only ship through the link's available capacity.
C2  The buyer's physical ordering rule is a constraint (upper bound max(S_max, IP0): orders are never cancelled). The v1 buyer orders up to S = fc_dem (Lhat + Rv + safety)
    (1 + hoard * recent stockout) x stock_mult, stock_mult in [1, 3], counting ALL outstanding orders (including
    backlog at a failed supplier) in its inventory position IP. So the plan must keep S_base <= IP_w <= S_max: it
    cannot order less than the default buyer, nor more than stock_mult = 3 allows. Orders are split by shares only.
C3  Surge capacity ramps up (1 - exp(-7 (w+1) / ramp_days)) instead of being available in week 0.
C4  Shipments arrive after the link's transit time (split over two weeks), not the structural qc + transit lead
    (production lag is already in the availability buffer delay).
C6  Shortage timing: an LP is indifferent to when a fixed amount of shortage occurs; the physical buyer dispenses while
    stock lasts. A 2 % preference for later shortages selects the physically consistent timing.
C7  Production-response lag: extra output above the link's current shipping rate (recent receipts, observable) needs
    production + QC release + batch wait (qc_days + batch_interval / 2) before it can ship; until then only the
    current rate plus a finished-goods buffer (nominal x fg_days, scaled by availability) can be shipped.
C8  Shared API supply: all links whose active ingredient comes from the same API maker share its capacity
    (sum of the makers' (site, molecule) needs x (1 + headroom), with its own surge ramp and event path).
C9  Terminal condition: without a value for stock left at the horizon an LP runs inventory down to zero in its last
    weeks (and orders whatever is cheapest). A slack z_p >= safety stock - I_{p,W-1}, penalised at the shortage
    penalty, values ending inventory like avoided future shortage. Plans are re-made weekly, so only early weeks execute.
C10 Order shares respect the Phase 7 safety rule: a link's share may rise only up to what its normal + surge capacity
    can ship at peak demand (as the Phase 5 first stage did), so plans are not rejected by safety for that reason.
C5  Scenarios = the confirmed disruption(s) only, with the Phase 6 residual-duration branches (no predicted new onsets:
    recovery is never planned for unconfirmed events). Orders are shared across branches until the earliest branch
    can end (non-anticipativity).

Optimal = optimal for THIS linear model under HiGHS' optimality tolerance; zero unmet demand is not required.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..closedloop import scenarios as SC
from ..prescribe.milp import BACKLOG_HOLD_MULT, HOLD_YEAR

TIMING_EPS = 0.02


@dataclass
class RecoveryPlan:
    t: int
    W: int
    status: int
    message: str
    objective: float
    runtime: float
    weights: np.ndarray                    # (S,) branch weights
    orders: np.ndarray                     # (S, L, W)
    ship: np.ndarray                       # (S, L, W) y + g
    surge: np.ndarray                      # (S, L, W)
    backlog: np.ndarray                    # (S, L, W)
    inventory: np.ndarray                  # (S, P, W)
    unmet: np.ndarray                      # (S, P, W)
    ip: np.ndarray                         # (S, P, W) planned inventory position at end of week
    S_base: np.ndarray                     # (P,)
    S_max: np.ndarray                      # (P,)
    demand: np.ndarray                     # (P, W)
    w_na: int
    inputs: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == 0

    def expected(self, name):
        return np.einsum("s,s...->...", self.weights, getattr(self, name))

    def shares(self, w):
        """Executable order split for week w (shared orders before w_na, else branch-weighted)."""
        o = self.expected("orders")[:, w]
        return o

    def planned_unmet(self, weeks):
        return float(self.expected("unmet")[:, :weeks].sum())


def buyer_levels(state, twin, pd_):
    """S_base (default buyer, m = 1) and S_max (m = 3) per product from OBSERVABLE quantities: recent demand rate, the
    twin's review / safety parameters and whether the buyer itself had a stockout in the last 14 days."""
    P, LK = twin["products"], twin["links"]
    nP = len(P)
    lp = np.array([L["product"] for L in LK]); share0 = np.array([L["share0"] for L in LK])
    tr = np.array([L["transit_days"] for L in LK])
    Lhat = np.zeros(nP); np.add.at(Lhat, lp, share0 * (tr + 3))
    Rv = np.array([p["review_period"] for p in P]); safety = np.array([p["safety_days"] for p in P])
    hoard = np.array([p["hoard"] for p in P])
    dem = np.array([state.estimated["demand_d"].get(p, pd_.demand[p, 0] / 7) for p in range(nP)])
    inv_hist = state.hist["inventory"][:, max(0, state.t - 14):state.t]
    so = np.array([np.isfinite(inv_hist[p]).any() and np.nanmin(inv_hist[p]) <= 1e-6 for p in range(nP)])
    base = dem * (Lhat + Rv + safety)
    mult = 1.0 + hoard * so
    return base * mult, 3.0 * base * mult, dem


def in_transit_estimate(state, twin, window=14):
    """Observable split of outstanding orders: in transit ~ recent receipt rate x transit days (capped by outstanding)."""
    LK = twin["links"]; t = state.t
    out = np.asarray(state.known["outstanding"], float)
    rec = state.hist["receipts"][:, max(0, t - window):t]
    rate = np.array([np.nanmean(r) if np.isfinite(r).any() else 0.0 for r in rec])
    tr = np.array([L["transit_days"] for L in LK], float)
    T0 = np.minimum(out, rate * tr)
    return T0, np.maximum(0.0, out - T0)


def branch_inputs(pd_, twin, branches, disc_links, true_events=None):
    """Availability A (S, L, W) and transit multiplier per branch. true_events (evaluation-only controlled tests)
    replaces the diagnosis branches by the actual simulator events."""
    t = pd_.t
    disc = [dict(type="discontinuation", category="supply", tier="product_line", node=f"LINK-{int(l)}", start=t - 1, end=None)
            for l in disc_links]
    sets = [list(true_events)] if true_events is not None else [list(b) for b in branches]
    A, LT = [], []
    Lk = pd_.links
    days = np.arange(t, t + 7 * pd_.W)
    for evs in sets:
        a, _ = SC.availability(pd_, twin, evs + disc, reject=True)
        lt = np.ones((len(Lk), pd_.W))
        for e in evs:
            if e.get("type") == "logistics_disruption":
                on = (days >= e["start"]) & (days < (e["end"] if e.get("end") is not None else 10 ** 9))
                wk = on.reshape(pd_.W, 7).any(1)
                for j in range(len(Lk)):
                    if Lk.mfr.iat[j] == e["node"]:
                        lt[j] = np.where(wk, max(lt[j].max(), float(e.get("lt_mult", 1.0))), lt[j])
        A.append(a); LT.append(lt)
    return np.array(A), np.array(LT)


def api_inputs(pd_, twin, sets):
    """C8. Per API maker a: weekly capacity Kapi = 7 x sum over its links of nominal x peak x (1 + API headroom) (the v1
    simulator's definition, in product units), its surge max / ramp, and per branch its availability path (v1 capacity
    ODE on the API maker's own or regional capacity events, delayed by the smallest linked API + finished-goods buffer).
    `sets` = list of event lists (one per branch)."""
    from ..sim import pharmasim as ps
    A_ = {a["node_id"]: a for a in twin["api_suppliers"]}
    mh = {m["node_id"]: m["headroom"] for m in twin["manufacturers"]}
    region = {x["node_id"]: x["region"] for x in twin["manufacturers"] + twin["api_suppliers"]}
    Lk = pd_.links; la = Lk.api.to_numpy()
    apis = sorted(set(la))
    t, Wn = pd_.t, pd_.W
    nd = t + 7 * Wn + 400
    days = np.arange(t, t + 7 * Wn)
    Kapi, Aapi = {}, np.ones((len(sets), len(apis), Wn))
    for k, a in enumerate(apis):
        ls = np.where(la == a)[0]
        Kapi[a] = 7.0 * sum(float(Lk.Kcap.iat[l]) / (1.0 + mh[Lk.mfr.iat[l]]) for l in ls) * (1.0 + A_[a]["headroom"])
        delay = int(min(int(Lk.fg_days.iat[l] + Lk.api_stock_days.iat[l]) for l in ls))
        for b, evs in enumerate(sets):
            ev = [e for e in evs if "floor" in e and (e["node"] == a or e["node"] == f"REGION-{region.get(a)}")]
            if ev:
                cp = ps._capacity_path(nd, ev, 0)[0]
                Aapi[b, k] = cp[np.clip(days - delay, 0, nd - 1)].reshape(Wn, 7).mean(1)
    return apis, Kapi, Aapi, {a: A_[a]["surge_max"] for a in apis}, {a: A_[a]["ramp_days"] for a in apis}


def solve(pd_, twin, state, A, LT, weights, w_na=1, demand=None, time_limit=60.0, api=None):
    """pd_: Phase 6 make_pdata output (current state, held / down links, re-based shares). A, LT: (S, L, W)."""
    t0 = time.time()
    Lk = pd_.links; nL, nP, W = len(Lk), len(pd_.products), pd_.W
    S = len(weights); weights = np.asarray(weights, float) / np.sum(weights)
    prod = Lk["product"].to_numpy(); share0 = Lk.share0.to_numpy(); price = Lk.price.to_numpy()
    cbar = np.zeros(nP); np.add.at(cbar, prod, share0 * price)
    prem_unit = price - cbar[prod]
    Kw = 7 * Lk.Kcap.to_numpy(); Ks = Kw * Lk.surge_max.to_numpy()
    mfr_ramp = {m["node_id"]: m["ramp_days"] for m in twin["manufacturers"]}
    ramp = np.array([[1.0 - np.exp(-7.0 * (w + 1) / max(mfr_ramp.get(Lk.mfr.iat[l], 30.0), 1.0)) for w in range(W)] for l in range(nL)])
    tr = Lk.transit.to_numpy(float)
    h = HOLD_YEAR * pd_.price / 52.0
    dem = np.asarray(pd_.demand if demand is None else demand, float)[:, :W]
    Sb, Smax, drate = buyer_levels(state, twin, pd_)
    ss_target = drate * np.array([p_["safety_days"] for p_ in twin["products"]])
    T0, B0 = in_transit_estimate(state, twin)
    act = ~Lk.down.to_numpy(bool); held = Lk.held.to_numpy(bool)
    B0 = np.where(act, B0, 0.0)
    # C7: current shipping rate (observable recent receipts) and production-response lag per link
    tt = state.t
    rec = state.hist["receipts"][:, max(0, tt - 28):tt]
    r0 = np.array([7.0 * np.nanmean(r) if np.isfinite(r).any() else 0.0 for r in rec])
    qc = {int(L_["link_id"]): (L_["qc_days"], L_["batch_interval"]) for L_ in twin["links"]}
    kqc = np.array([int(np.ceil((qc[int(Lk.link.iat[l])][0] + qc[int(Lk.link.iat[l])][1] / 2.0) / 7.0)) for l in range(nL)])
    P_ = twin["products"]
    fgbuf = np.array([P_[int(prod[l])]["base_demand"] * float(Lk["share0_contract"].iat[l] if "share0_contract" in Lk else share0[l])
                      * float(Lk.fg_days.iat[l]) for l in range(nL)])
    IP0 = pd_.I0.copy(); np.add.at(IP0, prod, np.asarray(state.known["outstanding"], float))
    w_na = int(np.clip(w_na, 1, W))
    # ---------------- variables ----------------
    n_o_shared = nL * w_na
    n_o_branch = nL * (W - w_na)
    per = n_o_branch + 3 * nL * W + 2 * nP * W + nP
    n = n_o_shared + S * per

    def io(s, l, w):
        return l * w_na + w if w < w_na else n_o_shared + s * per + l * (W - w_na) + (w - w_na)
    def iy(s, l, w): return n_o_shared + s * per + n_o_branch + l * W + w
    def ig(s, l, w): return n_o_shared + s * per + n_o_branch + nL * W + l * W + w
    def ib(s, l, w): return n_o_shared + s * per + n_o_branch + 2 * nL * W + l * W + w
    def iI(s, p, w): return n_o_shared + s * per + n_o_branch + 3 * nL * W + p * W + w
    def iu(s, p, w): return n_o_shared + s * per + n_o_branch + 3 * nL * W + nP * W + p * W + w
    def iz(s, p): return n_o_shared + s * per + n_o_branch + 3 * nL * W + 2 * nP * W + p
    lb = np.zeros(n); ub = np.full(n, np.inf); c = np.zeros(n)
    for s in range(S):
        for l in range(nL):
            for w in range(W):
                ws = weights[s] if w >= w_na else weights[s]          # shared vars accumulate sum_s w_s = 1
                c[io(s, l, w)] += ws * prem_unit[l]
                c[ig(s, l, w)] += weights[s] * Lk.prem.iat[l] * price[l]
                c[ib(s, l, w)] += weights[s] * BACKLOG_HOLD_MULT * h[prod[l]]
                ub[iy(s, l, w)] = A[s, l, w] * Kw[l] if act[l] else 0.0
                ub[ig(s, l, w)] = A[s, l, w] * Ks[l] * ramp[l, w] if act[l] and w >= kqc[l] else 0.0
                if not act[l]:
                    ub[io(s, l, w)] = 0.0
        for p in range(nP):
            c[iz(s, p)] += weights[s] * pd_.penalty[p]                 # C9 terminal shortfall below safety stock
            for w in range(W):
                c[iI(s, p, w)] += weights[s] * h[p]
                # C6 dispensing order: the physical buyer dispenses while stock lasts (unmet only when inventory is
                # empty). An LP is indifferent to WHEN a fixed shortage occurs; a 2 % preference for later shortages
                # selects the physically consistent timing (complementarity I_w * u_w = 0 cannot be written linearly).
                c[iu(s, p, w)] += weights[s] * pd_.penalty[p] * (1.0 + TIMING_EPS * (W - 1 - w) / max(W - 1, 1))
                ub[iu(s, p, w)] = dem[p, w]
    # ---------------- constraints ----------------
    Re, Ce, Ve, be = [], [], [], []
    Ri, Ci, Vi, bi = [], [], [], []
    re = ri = 0

    def eq(cols, vals, rhs):
        nonlocal re
        Re.extend([re] * len(cols)); Ce.extend(cols); Ve.extend(vals); be.append(rhs); re += 1

    def le(cols, vals, rhs):
        nonlocal ri
        Ri.extend([ri] * len(cols)); Ci.extend(cols); Vi.extend(vals); bi.append(rhs); ri += 1
    # pipeline (in transit at t) arrives uniformly over the transit time
    pipe = np.zeros((nP, W))
    for l in range(nL):
        dd = max(1.0, tr[l])
        for d in range(int(np.ceil(dd))):
            w = d // 7
            if w < W:
                pipe[prod[l], w] += T0[l] / np.ceil(dd)
    shared_done = set()
    for s in range(S):
        for l in range(nL):
            for w in range(W):                                        # backlog: b_w = b_{w-1} + o_w - y_w - g_w
                cols = [ib(s, l, w), io(s, l, w), iy(s, l, w), ig(s, l, w)]; vals = [1.0, -1.0, 1.0, 1.0]
                if w > 0:
                    cols.append(ib(s, l, w - 1)); vals.append(-1.0)
                eq(cols, vals, B0[l] if w == 0 else 0.0)
        dmax = dem.max(1)
        capw = A[s].max(1) * 0 + Kw + Ks                              # normal + surge capacity per week (safety rule)
        for p in range(nP):                                           # C10: a link may not get more order share than its
            ls = np.where(prod == p)[0]                               # normal + surge capacity can ship, unless it
            for l in ls:                                              # already had that share (Phase 7 safety check)
                if not act[l] or len(ls) < 2:
                    continue
                lim = max(capw[l] / max(dmax[p], 1e-9), share0[l])
                if lim >= 1.0:
                    continue
                for w in range(W):
                    if w < w_na and (("cap", l, w) in shared_done):
                        continue
                    le([io(s, l, w)] + [io(s, k, w) for k in ls], [1.0] + [-lim] * len(ls), 0.0)
                    if w < w_na:
                        shared_done.add(("cap", l, w))
        for p in range(nP):                                           # held links: no share increase (Phase 5 R2)
            ls = np.where(prod == p)[0]
            for l in ls:
                if held[l] and act[l]:
                    for w in range(W):
                        if w < w_na and (l, w) in shared_done:
                            continue
                        cols = [io(s, l, w)] + [io(s, k, w) for k in ls]
                        vals = [1.0] + [-share0[l]] * len(ls)
                        le(cols, vals, 0.0)
                        if w < w_na:
                            shared_done.add((l, w))
        for l in range(nL):                                           # C7: before the production lag has passed, ship at
            if not act[l]:                                            # most the current rate + the finished-goods buffer
                continue
            kk = min(kqc[l], W)
            for w in range(kk):
                le([iy(s, l, w), ig(s, l, w)], [1.0, 1.0], r0[l] * min(1.0, A[s, l, w] / max(A[s, l, 0], 1e-6)) + fgbuf[l] * A[s, l, w])
            if kk > 0:
                cols = [iy(s, l, w) for w in range(kk)] + [ig(s, l, w) for w in range(kk)]
                le(cols, [1.0] * len(cols), kk * r0[l] + fgbuf[l] * A[s, l, 0])
        if api is not None:                                           # C8: shared API maker capacity per week
            apis, Kapi, Aapi, asm, aramp = api
            la = Lk.api.to_numpy()
            for k, a in enumerate(apis):
                ls = np.where((la == a) & act)[0]
                if not len(ls):
                    continue
                for w in range(W):
                    cap = Kapi[a] * Aapi[min(s, Aapi.shape[0] - 1), k, w] * (1.0 + asm[a] * (1.0 - np.exp(-7.0 * (w + 1) / max(aramp[a], 1.0))))
                    cols = [iy(s, l, w) for l in ls] + [ig(s, l, w) for l in ls]
                    le(cols, [1.0] * len(cols), cap)
        arr = {}
        for l in range(nL):
            for w in range(W):
                d = tr[l] * LT[s, l, w]
                k = int(d // 7); f1 = (d - 7 * k) / 7.0
                for kk, f in ((k, 1 - f1), (k + 1, f1)):
                    if f > 1e-9 and w + kk < W:
                        arr.setdefault((prod[l], w + kk), []).append((l, w, f))
        for p in range(nP):
            ls = np.where(prod == p)[0]
            for w in range(W):                                        # inventory balance
                cols = [iI(s, p, w), iu(s, p, w)]; vals = [1.0, -1.0]
                if w > 0:
                    cols.append(iI(s, p, w - 1)); vals.append(-1.0)
                for (l, ww, f) in arr.get((p, w), []):
                    cols += [iy(s, l, ww), ig(s, l, ww)]; vals += [-f, -f]
                eq(cols, vals, pipe[p, w] - dem[p, w] + (pd_.I0[p] if w == 0 else 0.0))
                # buyer's inventory position IP_w = IP0 + sum_{k<=w} (orders - dispensed); dispensed = dem - u
                cols, vals = [], []
                for k in range(w + 1):
                    for l in ls:
                        cols.append(io(s, l, k)); vals.append(1.0)
                    cols.append(iu(s, p, k)); vals.append(1.0)
                base_ip = IP0[p] - dem[p, :w + 1].sum()
                if act[ls].any():                                     # IP_w >= S_base (m >= 1): the default buyer always
                    le([*cols], [-v for v in vals], -(Sb[p] - base_ip))   # orders up to S_base on its active lines
                le(cols, vals, max(Smax[p], IP0[p]) - base_ip)        # IP_w <= S_max (m <= 3); an existing excess
                                                                      # (e.g. backlog at a failed supplier) is not
                                                                      # cancelled, so the bound is max(S_max, IP0)
            le([iI(s, p, W - 1), iz(s, p)], [-1.0, -1.0], -ss_target[p])  # C9: I_{W-1} + z >= safety stock
    Aeq = coo_matrix((Ve, (Re, Ce)), shape=(re, n)).tocsr()
    Aub = coo_matrix((Vi, (Ri, Ci)), shape=(ri, n)).tocsr()
    res = linprog(c, A_ub=Aub, b_ub=np.array(bi), A_eq=Aeq, b_eq=np.array(be), bounds=np.c_[lb, ub], method="highs",
                  options=dict(time_limit=time_limit, presolve=True))
    rt = time.time() - t0
    shp = lambda f, a, b_: np.zeros((S, a, b_)) if res.x is None else np.array([[[res.x[f(s, i, w)] for w in range(W)] for i in range(a)] for s in range(S)])
    if res.x is None:
        z = np.zeros((S, nL, W)); zp = np.zeros((S, nP, W))
        return RecoveryPlan(pd_.t, W, int(res.status), str(res.message), np.nan, rt, weights, z, z, z, z, zp, zp, zp, Sb, Smax, dem, w_na,
                            dict(B0=B0, T0=T0, IP0=IP0))
    o = shp(io, nL, W); y = shp(iy, nL, W); g = shp(ig, nL, W); b = shp(ib, nL, W)
    I = shp(iI, nP, W); u = shp(iu, nP, W)
    ip = np.zeros((S, nP, W))
    for s in range(S):
        for p in range(nP):
            ls = np.where(prod == p)[0]
            ip[s, p] = IP0[p] + np.cumsum(o[s, ls].sum(0) - (dem[p] - u[s, p]))
    return RecoveryPlan(pd_.t, W, int(res.status), str(res.message), float(res.fun), rt, weights, o, y + g, g, b, I, u, ip, Sb, Smax,
                        dem, w_na, dict(B0=B0, T0=T0, IP0=IP0, A=A, LT=LT))


def plan(pd_, twin, state, sets, weights, inactive_links, w_na=1, demand=None):
    """Recovery LP from branch event sets (diagnosis branches, or [true events] in controlled evaluation)."""
    A, LT = branch_inputs(pd_, twin, sets, inactive_links)
    disc = [dict(type="discontinuation", node=f"LINK-{int(l)}") for l in inactive_links]
    return solve(pd_, twin, state, A, LT, weights, w_na=w_na, demand=demand, api=api_inputs(pd_, twin, [list(x) for x in sets]))


def scope_products(pd_, confirmed_nodes):
    """Products whose decisions the recovery schedule may change: any product with a link at a confirmed node, plus
    products sharing an API maker with those links (shared capacity, C8). Other products keep the default buyer."""
    Lk = pd_.links
    hit = Lk.mfr.isin(confirmed_nodes) | Lk.api.isin(confirmed_nodes)
    apis = set(Lk.api[hit])
    prods = set(Lk["product"][hit]) | set(Lk["product"][Lk.api.isin(apis)])
    return sorted(int(p) for p in prods)
