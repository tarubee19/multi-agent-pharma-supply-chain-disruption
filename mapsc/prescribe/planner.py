"""
Phase 5 - operational planner: from observable data to an executable plan for each method (§3 of the design).

    ctx  = make_context(tables, t, twin, state, active_nodes)          # observable only
    plan = plan_method("sp", ctx, fc, gen, probability_mode="nominal", lam=0.0)
    plan -> dict(m, sigma, recourse, info)   executed by policies.PlanPolicy

Never reads hidden truth. (The oracle lives in oracle.py and is wired in only by evaluation scripts.)
"""
from __future__ import annotations

import copy
import time

import numpy as np

from . import data as D
from . import milp
from .data import M_LEVELS


def make_context(tables, t, twin, state, active_nodes=()):
    held = D.regulatory_holds(tables, t)
    base = D.build(twin, t, state, held=held, down=active_nodes)
    return dict(tables=tables, t=t, twin=twin, base=base, active=list(active_nodes), held=held, scen={})


def scenarios(ctx, fc, gen, probability_mode="nominal", n=200, seed=0, correlation=True, severity_stress=False):
    key = (probability_mode, n, seed, correlation, severity_stress)
    if key not in ctx["scen"]:
        res = gen.generate(ctx["tables"], ctx["t"], fc, twin=ctx["twin"], n_scenarios=n, seed=seed, probability_mode=probability_mode,
                           simulate=False, correlation=correlation, active_nodes=ctx["active"])
        if severity_stress:                                             # planner-side severity stress
            ev = res.events.copy()
            cap = ev.event_type != "logistics_disruption"
            ev.loc[cap, "severity"] = np.minimum(1.0, 1.3 * ev.loc[cap, "severity"])
            ev.loc[~ev.permanent, "duration"] = 1.5 * ev.loc[~ev.permanent, "duration"]
            res.events = ev
        ctx["scen"][key] = res
    return ctx["scen"][key]


def with_scenarios(ctx, res, max_scen=None, detect_weeks=None):
    pd_ = copy.copy(ctx["base"])
    if detect_weeks is not None:
        old = D.DETECT_WEEKS; D.DETECT_WEEKS = detect_weeks
    try:
        pd_ = D.attach_scenarios(pd_, ctx["twin"], res, max_scen=max_scen)
    finally:
        if detect_weeks is not None:
            D.DETECT_WEEKS = old
    return pd_


def expected_value(pd_):
    """Deterministic (EV) problem: one scenario with probability-weighted availability, nominal leads, and the
    disruptive-mass-weighted mean detection week."""
    e = copy.copy(pd_)
    w = pd_.weights
    e.A = (w[:, None, None] * pd_.A).sum(0)[None]
    e.lead = pd_.lead[[0]] if "S_NONE" not in pd_.scen_ids else pd_.lead[[pd_.scen_ids.index("S_NONE")]]
    dis = np.array([s != "S_NONE" for s in pd_.scen_ids])
    e.tau = np.array([int(round((w[dis] * pd_.tau[dis]).sum() / w[dis].sum())) if dis.any() and w[dis].sum() > 0 else pd_.W])
    e.weights = np.array([1.0]); e.scen_ids = ["EV"]
    return e


def greedy_first_stage(pd_ev, step=0.25):
    """Greedy proactive heuristic on the EV problem: start from no preparation and repeatedly raise the stock
    multiplier of the single product with the largest cost reduction by `step`, until no step helps."""
    nP = len(pd_ev.products); sig = pd_ev.links.share0.to_numpy()
    m = np.ones(nP)
    cur = milp.solve(pd_ev, fixed=dict(m=m, sigma=sig)).objective
    n_eval = 1
    while True:
        best, best_val = None, cur
        for p in range(nP):
            if m[p] + step > M_LEVELS[-1] + 1e-9:
                continue
            mm = m.copy(); mm[p] += step
            v = milp.solve(pd_ev, fixed=dict(m=mm, sigma=sig)).objective; n_eval += 1
            if v < best_val - 1e-6:
                best, best_val = p, v
        if best is None:
            return m, sig, cur, n_eval
        m[best] += step; cur = best_val


def plan_method(method, ctx, fc=None, gen=None, probability_mode="nominal", lam=0.0, alpha=0.9, n=200, seed=0,
                severity_stress=False, correlation=True, max_scen=None, detect_weeks=None, cost_mult=None, first_stage=("stock", "shift"),
                pdata=None):
    """Returns dict(m, sigma, recourse, info). pdata: optional prepared PlanData (used by evaluation-only oracle)."""
    t0 = time.time()
    nP = len(ctx["base"].products)
    if method == "reactive_default":
        return dict(m=None, sigma=None, recourse="none", info=dict(runtime=0.0, solver="none"))
    if method == "reactive_rr":
        return dict(m=None, sigma=None, recourse="rr", info=dict(runtime=0.0, solver="none"))
    if method == "paper_greedy":
        return dict(m=None, sigma=None, recourse="greedy", info=dict(runtime=0.0, solver="none"))
    if pdata is None:
        res = scenarios(ctx, fc, gen, probability_mode, n, seed, correlation, severity_stress)
        pdata = with_scenarios(ctx, res, max_scen, detect_weeks)
    if cost_mult:
        pdata = copy.copy(pdata)
        pdata.price = pdata.price * cost_mult.get("holding", 1.0)       # holding cost scales with the price used for h
        pdata.penalty = pdata.penalty * cost_mult.get("penalty", 1.0)
    if method == "greedy_proactive":
        ev = expected_value(pdata)
        m, sig, obj, k = greedy_first_stage(ev)
        return dict(m=m, sigma=sig, recourse="rr", info=dict(runtime=time.time() - t0, solver=f"greedy ({k} LP evaluations)", objective=obj,
                                                              n_scen=len(pdata.weights)))
    if method == "deterministic":
        pdata = expected_value(pdata)
    r = milp.solve(pdata, lam=lam, alpha=alpha)
    m, sig = r.m, r.sigma
    if "stock" not in first_stage:
        m = np.ones(nP)
    if "shift" not in first_stage:
        sig = pdata.links.share0.to_numpy()
    if not np.isfinite(r.objective):                                     # solver failure -> no preparation (recorded)
        m, sig = np.ones(nP), pdata.links.share0.to_numpy()
    return dict(m=m, sigma=sig, recourse="rr",
                info=dict(runtime=time.time() - t0, solve_time=r.runtime, status=r.status, message=r.message[:120], objective=r.objective,
                          expected_cost=r.expected_cost, cvar=r.cvar, n_vars=r.n_vars, n_cons=r.n_cons, n_scen=len(pdata.weights),
                          optimal=bool(r.status == 0), mip_gap=r.mip_gap, plan_scen_costs=r.scen_cost.tolist() if len(r.scen_cost) < 400 else None))
