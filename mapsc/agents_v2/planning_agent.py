"""
Agent F - Planning and optimisation (deterministic: the Phase 5 two-stage LP over the WHOLE network - all products,
links, shared capacities, critical penalties - built from the Phase 6 current state and the current scenario set).

Numbers in a PlanProposal are copied from the solver result only. Compliance rejections are turned into constraints
for a bounded re-plan (held / blocked links), never into manual edits of the solution.
"""
from __future__ import annotations

import copy

import numpy as np

from .messages import PlanProposal


class PlanningAgent:
    name = "planning"

    def __init__(self, ctx, toolbox):
        self.ctx, self.tb = ctx, toolbox

    def run(self, blocked_links=(), held_links=(), attempt=1, extra_allocations=()):
        ctx = self.ctx
        if ctx.scen_pdata is None or ctx.scen_cycle != ctx.t:
            raise RuntimeError("planning requires the current cycle's scenario set")
        pd_ = copy.copy(ctx.scen_pdata)
        cons = []
        if blocked_links or held_links:
            L = pd_.links.copy()
            for l in blocked_links:
                L.loc[l, "down"] = True; cons.append(dict(link=int(l), constraint="blocked"))
            for l in held_links:
                L.loc[l, "held"] = True; cons.append(dict(link=int(l), constraint="no_increase"))
            pd_.links = L
        r = self.tb.call("solve_lp", pd_)
        ok = r.status == 0 and np.isfinite(r.objective)
        nxt = min(ctx.cfg.schedule_weeks, pd_.W)
        if ok:
            I_path = np.einsum("s,spw->pw", pd_.weights, r.sol["I"])
            planned_u = float(np.einsum("s,spw->", pd_.weights, r.sol["u"][:, :, :nxt]))
            dec = self.tb.call("plan_decompose", pd_, r.sol)
            per = {str(p): dict(exp_shortage_cost=round(float(dec["shortage"][p]), 2), exp_prep_cost=round(float(dec["prep"][p]), 2),
                                exp_unmet=round(float(dec["unmet"][p]), 2)) for p in range(len(pd_.products))}
        else:
            I_path, planned_u, per = np.zeros((len(pd_.products), pd_.W)), float("nan"), {}
        pd_._planned_I = I_path
        m = [float(x) for x in (r.m if ok else np.ones(len(pd_.products)))]
        s = [float(x) for x in (r.sigma if ok else pd_.links.share0.to_numpy())]
        digest = ctx.state.digest()
        extra = [dict(e) for e in extra_allocations]
        p = PlanProposal(meta=ctx.meta(self.name, evidence=[ctx.scen_msg, ctx.diag_msg, ctx.forecast_msg], tool="prescribe.milp.solve(HiGHS LP)",
                                       model_version=f"phase5 LP lam={ctx.cfg.lam} alpha={ctx.cfg.alpha}", status="predicted"),
                         plan_hash=PlanProposal.hash_of(m, s, extra, ctx.t, digest), decision_day=ctx.t, state_digest=digest,
                         scenario_msg=ctx.scen_msg, m=m, sigma=s, objective=float(r.objective) if ok else float("nan"),
                         expected_cost=float(r.expected_cost) if ok else float("nan"), cvar=float(r.cvar) if ok and r.cvar is not None else None,
                         solver_status=int(r.status), solver_message=str(r.message)[:120], runtime_s=float(r.runtime),
                         planned_unmet_next=planned_u, planned_inventory_next=[float(x) for x in I_path[:, nxt - 1]],
                         per_product=per, extra_allocations=extra, constraints_added=cons, attempt=attempt)
        p._weights_check = float(np.dot(pd_.weights, r.scen_cost)) if ok else None
        ctx.pending_plan = ctx.put(p); ctx.pending_pdata = pd_
        return p
