"""
Agent E - Scenario generation (deterministic: Phase 4 ScenarioGenerator with diagnosed-active nodes removed from the
ordinary risk set + Phase 6 conditioning on diagnosis branches and the quality-failure availability adapter).

Weights are produced by Phase 4 / Phase 6 code only and checked (sum 1, >= 0). The no-disruption scenario and the
shared-root correlation are preserved by Phase 4.
"""
from __future__ import annotations

import numpy as np

from .messages import ScenarioSet


class ScenarioAgent:
    name = "scenario"

    def __init__(self, ctx, toolbox):
        self.ctx, self.tb = ctx, toolbox

    def run(self):
        ctx = self.ctx
        if ctx.state is None or ctx.diag is None:
            raise RuntimeError("scenario generation requires a diagnosis of the current cycle")
        seed = int(ctx.seed) + ctx.t                               # Phase 6 convention: 1000*i + day
        res = self.tb.call("generate_scenarios", ctx.t, ctx.diag["active_nodes"], seed)
        pd_, summ = self.tb.call("attach_branches", ctx.state, ctx.diag, res, seed)
        w = pd_.weights
        if not (abs(w.sum() - 1) < 1e-9 and (w >= 0).all()):
            raise ValueError("invalid scenario weights")
        ev = res.events
        top = []
        for i in np.argsort(-w)[:5]:
            sid = pd_.scen_ids[i].split("|")[0]
            rows = ev[ev.scenario_id == sid] if len(ev) else ev
            top.append(dict(id=pd_.scen_ids[i], weight=round(float(w[i]), 5),
                            events=[dict(node=r.node_id, type=r.event_type, onset=int(r.onset_day), severity=round(float(r.severity), 3),
                                         duration="permanent" if r.duration is None or r.duration != r.duration else int(r.duration)) for r in rows.itertuples()][:6] if len(rows) else []))
        plan = ctx.get(ctx.plan_in_force)
        prev_scen = ctx.get(plan.scenario_msg) if plan is not None else None
        s = ScenarioSet(meta=ctx.meta(self.name, evidence=[ctx.forecast_msg or "", ctx.diag_msg or ""], tool="ScenarioGenerator.generate+closedloop.scenarios.attach",
                                      model_version=f"phase4 generator; mode={ctx.cfg.risk_mode}", status="predicted"),
                        n_scenarios=len(w), n_branches=summ["n_branches"], weight_sum=float(w.sum()), weight_min=float(w.min()),
                        mass_disruptive=summ["mass_disruptive"], exp_avail_loss=summ["exp_avail_loss"], top=top,
                        probability_mode=ctx.cfg.risk_mode, seed=seed,
                        change_vs_plan=None if prev_scen is None else float(summ["exp_avail_loss"] - prev_scen.exp_avail_loss))
        ctx.scen_res, ctx.scen_pdata = res, pd_
        ctx.scen_msg = ctx.put(s); ctx.scen_cycle = ctx.t
        return s
