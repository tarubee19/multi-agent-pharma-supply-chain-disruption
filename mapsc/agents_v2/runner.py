"""
Phase 7 - entry point: MultiAgentRunner (event-driven execution over the unchanged v1 simulator).

    runner = MultiAgentRunner(world, twin, tables, fc, gen, dur, kcap, cfg=OrchestrationConfig(mode="dynamic"), llm=...)
    result = runner.run(t0)

`world` must expose only run(policy) and observe(out, t, snapshot) (Phase 6 World satisfies this; hidden truth is
never passed to agents). Each weekly simulator hook day t: replay the committed log (gateway) on the simulator,
observe days < t + hook snapshot, invoke the LangGraph cycle. fixed mode (B1) invokes the graph only on Phase 6 trigger
cycles (scheduled / event report / closure / line change); dynamic (B2) and hybrid (B3) invoke it every cycle and let
the coordinator decide what (if anything) to do.
"""
from __future__ import annotations

import time

import numpy as np

from ..closedloop.engine import HOOK_PHASE, _new_reports
from ..closedloop.execution import LogPolicy
from .audit_agent import AuditAgent
from .compliance_agent import ComplianceAgent
from .config import OrchestrationConfig
from .coordinator import Coordinator
from .diagnosis_agent import DiagnosisAgent
from .forecasting_agent import ForecastingAgent
from .graph import build_graph
from .llm_config import LLMClient
from .monitoring_agent import MonitoringAgent
from .planning_agent import PlanningAgent
from .safety_agent import ExecutionGateway, SafetyAgent
from .scenario_agent import ScenarioAgent
from .state import RunContext
from .tools import ToolBox


class MultiAgentRunner:
    def __init__(self, world, twin, tables, fc, gen, dur, kcap, cfg=None, llm=None, seed=0):
        cfg = cfg or OrchestrationConfig()
        self.world = world
        self.ctx = ctx = RunContext(cfg=cfg, twin=twin, tables=tables, fc=fc, gen=gen, dur=dur, kcap=np.asarray(kcap, float),
                                    llm=llm or LLMClient(provider="none"), seed=seed)
        ctx.gateway = ExecutionGateway(ctx)
        use_llm = cfg.mode == "hybrid"
        self.monitoring = MonitoringAgent(ctx, ToolBox("monitoring", ctx), use_llm=use_llm)
        self.diagnosis = DiagnosisAgent(ctx, ToolBox("diagnosis", ctx), use_llm=use_llm)
        self.forecasting = ForecastingAgent(ctx, ToolBox("forecasting", ctx))
        self.scenario = ScenarioAgent(ctx, ToolBox("scenario", ctx))
        self.planning = PlanningAgent(ctx, ToolBox("planning", ctx))
        self.compliance = ComplianceAgent(ctx)
        self.safety = SafetyAgent(ctx)
        self.audit = AuditAgent(ctx, use_llm=use_llm)
        self.coordinator = Coordinator(ctx, cfg.mode)
        self.inject_extra, self.tamper = [], None                         # test / demonstration hooks (traces of rejections)
        self.timer = {}
        self.graph = build_graph(self)

    def cycle(self, t, obs):
        ctx = self.ctx
        ctx.new_cycle(t, obs)
        t1 = time.time()
        gs = self.graph.invoke(dict(t=t, path=[], steps=0, investigations=0, plan_attempts=0, flags={}),
                               config={"recursion_limit": ctx.cfg.recursion_limit})
        rec = dict(t=t, path=gs.get("path", []), latency_s=time.time() - t1, tool_calls=ctx.cycle_tool_calls,
                   executed=bool(gs.get("flags", {}).get("executed")), flags={k: v for k, v in gs.get("flags", {}).items() if not isinstance(v, dict)},
                   messages=list(ctx.cycle_msgs), decisions=[(d.action, d.source, d.reason) for d in ctx.decisions if d.meta.cycle == t])
        ctx.trace.append(rec)
        return rec

    def run(self, t0):
        ctx, cfg = self.ctx, self.ctx.cfg
        ctx.t0 = t0
        d0 = t0 + ((HOOK_PHASE - t0) % 7)
        ctx.t0_hook = d0
        prev_t, prev_active = t0 - 1, None
        t_start = time.time()
        for k in range(cfg.W):
            t = d0 + 7 * k
            if t >= t0 + 7 * cfg.W:
                break
            pol = LogPolicy(self.ctx.twin, t0, cfg.W, ctx.gateway.log, ctx.kcap)
            out = self.world.run(pol)
            obs = self.world.observe(out, t, pol.snap[t])
            if cfg.mode == "fixed":                                      # B1: Phase 6 trigger cycles only
                act = np.asarray(pol.snap[t]["active"], bool)
                trig = k == 0 or k % cfg.schedule_weeks == 0 or _new_reports(ctx.tables, prev_t, t) > 0 or \
                    (prev_active is not None and (act != prev_active).any())
                prev_t, prev_active = t, act
                if not trig:                                               # alerts of skipped weeks are picked up
                    continue                                               # at the next triggered cycle (as-of t)
            self.cycle(t, obs)
        pol = LogPolicy(self.ctx.twin, t0, cfg.W, ctx.gateway.log, ctx.kcap)
        out = self.world.run(pol)
        for rec in ctx.gateway.records:                                   # what the simulator actually executed
            rec.executed_actions = dict(stock_mult=np.round(pol.act.get(rec.committed_day, {}).get("stock_mult", []), 4).tolist(),
                                        share=np.round(pol.act.get(rec.committed_day, {}).get("share", []), 4).tolist())
        return dict(out=out, log=ctx.gateway.log, trace=ctx.trace, ctx=ctx, policy=pol, runtime=time.time() - t_start)
