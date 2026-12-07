"""
Phase 7 - authorised tool interfaces over the Phase 3-6 deterministic components (no numerical logic re-implemented).

Each tool is registered with the agents allowed to call it. Agents receive a ToolBox bound to their identity:
calling a tool outside the permission set raises PermissionError (and is recorded); every call is audited and counts
against the per-cycle tool budget. Hidden truth (World, oracle, labels, true_* columns) is never exposed as a tool.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..closedloop import reopt as RO
from ..closedloop import scenarios as SC
from ..closedloop.diagnosis import diagnose, observed_events
from ..closedloop.gating import decompose
from ..closedloop.state import build_state
from ..forecast.features import build_features, observable_tables, resolve
from .state import BudgetExceeded

ALERT_COLUMNS = ["alert_id", "source", "family", "entity_type", "entity_text", "reported_category", "status", "text",
                 "event_time", "publication_time", "observation_time", "forecast_prob", "duplicate_of"]   # observable only


# ----------------------------------------------------------------------------------------------- tool functions
def alerts_asof(ctx, lo, hi):
    """Alerts that became observable in (lo, hi] - observable columns only (no hidden entity / true_* fields)."""
    a = observable_tables(ctx.tables)["alerts_v2"]
    a = a[(a.observation_time > lo) & (a.observation_time <= hi)]
    return a[[c for c in ALERT_COLUMNS if c in a.columns]].sort_values(["observation_time", "alert_id"]).reset_index(drop=True)


def network_nodes(ctx):
    tw = ctx.twin
    return dict(mfr={m["node_id"]: m["region"] for m in tw["manufacturers"]}, api={x["node_id"]: x["region"] for x in tw["api_suppliers"]})


def resolve_text(ctx, text, entity_type):
    """Phase 3 resolver + in-network candidates (no LLM)."""
    nn = network_nodes(ctx); allnodes = {**nn["mfr"], **nn["api"]}
    regions = set(allnodes.values())
    if entity_type == "region":
        return (f"REGION-{text}", 1.0, [f"REGION-{text}"]) if text in regions else (None, 0.0, [])
    node, conf, reg = resolve(str(text))
    if node is not None:
        return (node, float(conf), [node]) if node in allnodes else (None, 0.0, [])
    if reg is not None:
        cands = sorted(n for n, r in nn["mfr"].items() if r == reg)
        if len(cands) == 1:
            return cands[0], 0.5, cands
        return None, 0.0, cands
    return None, 0.0, []


def build_cycle_state(ctx, extra_events=()):
    st = build_state(ctx.obs, ctx.tables, ctx.twin, committed=ctx.gateway.log if ctx.gateway else [])
    if extra_events:
        st.events = st.events + [dict(e) for e in extra_events if all(e["node"] != x["node"] for x in st.events)]
    return st


def run_diagnosis(ctx, state):
    pdx = RO.make_pdata(state, ctx.twin, None, W=ctx.cfg.horizon_weeks)
    return diagnose(state, pdx.links, ctx.twin, ctx.dur, mode=ctx.cfg.diagnosis_mode)


def forecast_nodes(ctx, t, exclude=()):
    """Phase 3 RiskForecaster on the network's nodes, as of t (features use observation_time <= t only)."""
    ob = observable_tables(ctx.tables)
    nv = ob["nodes_v2"].sort_values(["scenario_id", "node_id"]).reset_index(drop=True)[["scenario_id", "node_id"]]
    F = build_features(ctx.tables, nv, [int(t)])
    pr = ctx.fc.predict_features(F)
    probs, raw = {}, {}
    for r in pr.itertuples():
        probs.setdefault(r.node_id, {})[int(r.horizon)] = float(r.p_cal_monotone)
        raw.setdefault(r.node_id, {})[int(r.horizon)] = float(r.p_raw)
    num = [c for c in F.columns if c.startswith(("sig_", "num_"))]
    sparse = []
    if num:
        miss = F[num].isna().mean(1).to_numpy()
        sparse = [n for n, m_ in zip(F.node_id, miss) if m_ > 0.5]
    return probs, raw, sparse


def generate_scenarios(ctx, t, active_nodes, seed):
    return SC.refresh_risk(ctx.tables, t, ctx.twin, ctx.fc, ctx.gen, list(active_nodes), mode=ctx.cfg.risk_mode,
                           n=ctx.cfg.n_scenarios, seed=seed)


def attach_branches(ctx, state, diag, res, seed):
    pdata = RO.make_pdata(state, ctx.twin, None, W=ctx.cfg.horizon_weeks)
    return SC.attach(pdata, ctx.twin, res, diag, seed=seed)


def solve_lp(ctx, pdata, fixed=None):
    return RO.solve(pdata, ctx.cfg.lam, ctx.cfg.alpha, fixed=fixed)


def plan_decompose(ctx, pdata, sol):
    return decompose(pdata, sol)


# ----------------------------------------------------------------------------------------------- registry
REGISTRY = {
    "alerts_asof": (alerts_asof, {"monitoring"}),
    "resolve_text": (resolve_text, {"monitoring", "diagnosis"}),
    "build_cycle_state": (build_cycle_state, {"diagnosis"}),
    "run_diagnosis": (run_diagnosis, {"diagnosis"}),
    "forecast_nodes": (forecast_nodes, {"forecasting"}),
    "generate_scenarios": (generate_scenarios, {"scenario"}),
    "attach_branches": (attach_branches, {"scenario"}),
    "solve_lp": (solve_lp, {"planning"}),
    "plan_decompose": (plan_decompose, {"planning"}),
}


class ToolBox:
    def __init__(self, agent, ctx, registry=None):
        self.agent, self.ctx = agent, ctx
        self.registry = registry or REGISTRY

    def allowed(self):
        return sorted(k for k, (_, who) in self.registry.items() if self.agent in who)

    def call(self, name, *args, **kw):
        ctx = self.ctx
        if name not in self.registry:
            raise KeyError(f"unknown tool {name}")
        fn, who = self.registry[name]
        if self.agent not in who:
            ctx.log_audit(self.agent, name, False, 0.0, note="permission denied")
            raise PermissionError(f"agent '{self.agent}' may not call tool '{name}'")
        if ctx.cycle_tool_calls >= ctx.cfg.max_tool_calls:
            ctx.log_audit(self.agent, name, False, 0.0, note="tool budget exhausted")
            raise BudgetExceeded(f"tool budget {ctx.cfg.max_tool_calls} exhausted")
        ctx.cycle_tool_calls += 1
        t0 = time.time()
        try:
            out = fn(ctx, *args, **kw)
        except Exception as e:
            ctx.log_audit(self.agent, name, False, time.time() - t0, note=f"{type(e).__name__}: {str(e)[:200]}")
            raise
        ctx.log_audit(self.agent, name, True, time.time() - t0)
        return out
