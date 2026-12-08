"""
Phase 7R - the two LangGraph workflows and their runner. The Phase 7 graph (graph.py) and runner (runner.py) are
unchanged and remain the baselines.

WORKFLOW A (proactive risk intelligence; no planning or execution node exists in this graph):
    START -> intake -> dispatch ==Send==> {weather | logistics | operations | regulatory | financial | network}  (parallel)
          -> aggregate -?-> dispatch (one bounded follow-up round)  |  forecast -> recommend -> risk_assessment -> human -> END
WORKFLOW B (recovery; entered only through the confirmation agent):
    START -> confirm -?-> END (nothing confirmed / still active plan unchanged)
                     -> recovery_plan -> compliance -?-> safety -?-> execute -> audit -> END
                                                    \\-> audit (rejected: plan not executed; previous schedule continues)

    runner = V7RRunner(world, twin, tables, fc, dur, cfg=V7RConfig(human_policy="high_risk"), network_index=i)
    result = runner.run(t0)
"""
from __future__ import annotations

import concurrent.futures as cf
import operator
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Optional, TypedDict

import joblib
import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..closedloop.engine import HOOK_PHASE
from ..forecast.features import build_features, observable_tables
from ..prescribe import data as D
from . import fusion as FU
from .compliance_agent import ComplianceAgent
from .config import V7RConfig
from .confirmation import ConfirmationAgent
from .llm_config import LLMClient
from .messages import DecisionReport, EvidenceSummary, RiskEstimate, SpecialistFinding, SpecialistTask
from .preparedness import PreparednessAgent
from .recovery_agent import RecoveryAgent, RecoveryGateway, RecoverySafetyAgent
from .recovery_exec import RecoveryPolicy
from .risk_assessment_agent import RiskAssessmentAgent
from .specialists import REGISTRY, SpecialistTools, aggregate
from .state import RunContext


# ----------------------------------------------------------------------------------------------- context / state
@dataclass
class V7RContext(RunContext):
    experts: Any = None
    fusion: Any = None
    F: Any = None                          # the cycle's as-of feature table (shared, read-only for specialists)
    expert_probs: dict = field(default_factory=dict)
    state_held: Any = None
    pending_recovery: Any = None
    ledger_status: Any = None
    risk_msg: Optional[str] = None
    confirmed_nodes: list = field(default_factory=list)
    _lock: Any = field(default_factory=threading.Lock)

    def put(self, msg):
        with self._lock:
            return super().put(msg)


class AState(TypedDict, total=False):
    t: int
    round: int
    tasks: list
    findings: Annotated[list, operator.add]
    path: Annotated[list, operator.add]
    follow_up: list
    summary: str


class BState(TypedDict, total=False):
    t: int
    path: Annotated[list, operator.add]
    next: str
    confirmed: list
    flags: dict


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def load_fusion(d):
    if not d or not os.path.exists(os.path.join(d, "experts.joblib")):
        return None, None
    ex = FU.SpecialistExperts.load(d)
    meta = joblib.load(os.path.join(d, "meta.joblib")) if os.path.exists(os.path.join(d, "meta.joblib")) else None
    fm = None
    if meta is not None:
        fm = FU.FusionModel(ex, meta["chosen"], {H: m for H, m in meta["metas"].items()})
    return ex, fm


def asof_features(ctx):
    """Phase 3 as-of features for every node of the network at t + additional information (buyer books from the
    buyer's own observed ledger, partner / sister / region propagation)."""
    ob = observable_tables(ctx.tables)
    nv = ob["nodes_v2"].sort_values(["scenario_id", "node_id"]).reset_index(drop=True)[["scenario_id", "node_id"]]
    F = build_features(ctx.tables, nv, [int(ctx.t)])
    tw = ctx.twin; sid = F.scenario_id.iat[0]
    P = tw["products"]
    mm = {(x["mfr"], x["molecule"]): tw["api_suppliers"][x["api_node"]]["node_id"] for x in tw["mfr_molecule"]}
    links = pd.DataFrame([dict(scenario_id=sid, link_id=L["link_id"], manufacturer=tw["manufacturers"][L["mfr"]]["node_id"],
                               api_supplier=mm[(L["mfr"], P[L["product"]]["molecule_id"])]) for L in tw["links"]])
    o = ctx.obs; T = o["orders"].shape[1]
    ld = pd.DataFrame(dict(scenario_id=sid, link_id=np.repeat(np.arange(len(tw["links"])), T), day=np.tile(np.arange(T), len(tw["links"])),
                           orders_obs=o["orders"].reshape(-1), receipts_obs=o["receipts"].reshape(-1), outstanding_obs=o["outstanding"].reshape(-1)))
    bb = FU.buyer_books(ld, links, F[["scenario_id", "node_id", "t"]])
    pp = FU.propagation(F, links, ob["nodes_v2"])
    for c in bb.columns:
        F[c] = bb[c].to_numpy()
    for c in pp.columns:
        F[c] = pp[c].to_numpy()
    return F


# ----------------------------------------------------------------------------------------------- Workflow A
def build_proactive_graph(sys_):
    ctx = sys_.ctx
    names = list(ctx.cfg.specialists)

    def intake(s):
        sys_.prep.process_due()                                            # complete / fail / expire human actions
        ctx.confirmed_nodes = list(sys_.confirmation.confirmed)            # read-only: confirmed in earlier cycles
        ctx.F = asof_features(ctx)
        ctx.expert_probs = {}
        if ctx.experts is not None:
            lg = ctx.experts.predict_logits(ctx.F, 30)
            ctx.expert_probs = {g: dict(zip(ctx.F.node_id, _sigmoid(v))) for g, v in lg.items()}
        return dict(path=["intake"], round=0, findings=[])

    def dispatch(s):
        r = s.get("round", 0) + 1
        nodes = list(ctx.F.node_id)
        if r == 1:
            tasks = [dict(specialist=n, nodes=nodes, lookback=180) for n in names]
        else:
            tasks = [dict(specialist=f["specialist"], nodes=f["nodes"], lookback=365) for f in s.get("follow_up", [])]
        for tk in tasks:
            ctx.put(SpecialistTask(meta=ctx.meta("coordinator", evidence=[f"obs:{ctx.t}"], tool="dispatch", status="info"),
                                   specialist=tk["specialist"], nodes=tk["nodes"], round=r, lookback_days=tk["lookback"],
                                   reason="weekly investigation" if r == 1 else "coordinator follow-up"))
        return dict(round=r, tasks=tasks, path=[f"dispatch#{r}"])

    def fan_out(s):
        return [Send(tk["specialist"], dict(task=tk, round=s["round"])) for tk in s["tasks"]]

    def make_specialist(name):
        agent = REGISTRY[name]()

        def node(payload):
            tk, r = payload["task"], payload["round"]
            t0 = time.time()
            tools = SpecialistTools(ctx, ctx.F, ctx.expert_probs)
            inj = sys_.inject.get(name)                                     # test hook: delay / failure injection
            status, err, res = "ok", "", {}
            def work():
                if inj and inj.get("sleep"):
                    time.sleep(inj["sleep"])
                if inj and inj.get("fail"):
                    raise RuntimeError("injected failure")
                return agent.investigate(tools, tk["nodes"], lookback=tk["lookback"], cfg=ctx.cfg)
            ex = cf.ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(work)
            try:
                res = fut.result(timeout=ctx.cfg.specialist_timeout_s)
            except cf.TimeoutError:
                status, err = "timeout", f"no result within {ctx.cfg.specialist_timeout_s} s"
            except Exception as e:                                       # noqa: BLE001 - recorded, never silent
                status, err = "failed", f"{type(e).__name__}: {e}"[:300]
            ex.shutdown(wait=False, cancel_futures=True)
            t1 = time.time()
            latest = max([e_["observation_time"] for d in res.values() for e_ in d.get("evidence", []) if e_.get("observation_time") is not None],
                         default=ctx.t)
            f = SpecialistFinding(meta=ctx.meta(name, evidence=[f"obs:{ctx.t}"] + [f"alert:{e_['id']}" for d in res.values() for e_ in d.get("evidence", [])
                                                                                       if e_["kind"] == "alert"][:50],
                                                tool=f"{name}_specialist_v1", model_version="fusion-experts" if ctx.experts is not None else "rules",
                                                available_at=min(int(latest), ctx.t), status="predicted" if status == "ok" else "info"),
                                  specialist=name, round=r, status=status, error=err, duration_s=t1 - t0, started_at=t0, finished_at=t1,
                                  info_classes=list(agent.info_classes), nodes=res)
            ctx.put(f)
            return dict(findings=[f.meta.msg_id], path=[name])
        return node

    def agg(s):
        r = s["round"]
        fs = [ctx.get(i) for i in s["findings"]]
        cur = [f for f in fs if f.round == r]
        p3 = None
        nodes = list(ctx.F.node_id)
        out, failed, follow = aggregate(cur, nodes, r, ctx.cfg, p3)
        if r > 1:                                                           # merge follow-up findings into round-1 view
            prev = ctx.get(s.get("summary"))
            if prev is not None:
                for n, v in prev.nodes.items():
                    if n not in out or not any(n in f.nodes for f in cur):
                        out[n] = v
                    out[n]["follow_up_done"] = n in {x for f in cur for x in f.nodes}
            follow = []
        es = EvidenceSummary(meta=ctx.meta("coordinator", evidence=[f.meta.msg_id for f in cur], tool="aggregate", status="info"),
                             round=r, reported=[f.specialist for f in cur if f.status == "ok"], failed=failed, nodes=out, follow_up=follow)
        ctx.put(es)
        return dict(summary=es.meta.msg_id, follow_up=follow, path=[f"aggregate#{r}"])

    def after_agg(s):
        return "dispatch" if s.get("follow_up") and s["round"] < ctx.cfg.max_rounds else "forecast"

    def forecast(s):
        F = ctx.F
        pr = ctx.fc.predict_features(F[[c for c in F.columns if c not in FU.BB_COLS + FU.PROP_COLS]])
        p3 = {n: {} for n in F.node_id}; iv = {n: {} for n in F.node_id}
        for r in pr.itertuples():
            p3[r.node_id][int(r.horizon)] = float(r.p_cal_monotone); iv[r.node_id][int(r.horizon)] = [float(r.p_lo), float(r.p_hi)]
        probs = {n: dict(v) for n, v in p3.items()}
        source = {H: "phase3" for H in FU.HORIZONS}
        if ctx.fusion is not None and ctx.cfg.use_fusion:
            p3h = {H: np.array([p3[n][H] for n in F.node_id]) for H in FU.HORIZONS}
            fz = ctx.fusion.predict(F, p3h)
            for H in FU.HORIZONS:
                if ctx.fusion.chosen.get(H, "phase3") != "phase3":
                    source[H] = f"fusion:{ctx.fusion.chosen[H]}"
                    for n, v in zip(F.node_id, fz[H]):
                        probs[n][H] = float(v)
            for n in probs:                                                 # cumulative probabilities: monotone in H
                run = 0.0
                for H in FU.HORIZONS:
                    run = max(run, probs[n][H]); probs[n][H] = run
        est = RiskEstimate(meta=ctx.meta("forecasting", evidence=[s["summary"], f"obs:{ctx.t}"], tool="phase3 RiskForecaster" +
                                         (" + fusion" if any(v != "phase3" for v in source.values()) else ""),
                                         model_version=ctx.fc.version, status="predicted"),
                           probs=probs, phase3=p3, interval=iv, source=source, model_version=ctx.fc.version)
        ctx.put(est); ctx.risk_msg = est.meta.msg_id; ctx.forecast_msg = est.meta.msg_id
        return dict(path=["forecast"])

    def recommend(s):
        est = ctx.get(ctx.risk_msg); summ = ctx.get(s["summary"])
        fs = [ctx.get(i) for i in s["findings"] if ctx.get(i).round == 1]
        sys_.recs_by_node = sys_.prep.recommend(est, fs, summ)
        return dict(path=["recommend"])

    def assess(s):
        est = ctx.get(ctx.risk_msg); summ = ctx.get(s["summary"])
        fs = [ctx.get(i) for i in s["findings"]]
        merged = {}
        for f in fs:                                                        # latest round wins per specialist and node
            if f.status != "ok":
                continue
            m = merged.setdefault(f.specialist, f.model_copy(update=dict(nodes=dict(f.nodes))))
            if f.round > m.round:
                m.nodes.update(f.nodes)
        failed = [f for f in fs if f.status != "ok" and f.specialist not in merged]
        sys_.risk.run(est, summ, list(merged.values()) + failed, sys_.recs_by_node)
        return dict(path=["risk_assessment"])

    def human(s):
        sys_.prep.decide(ctx.get(ctx.risk_msg), sys_.recs_by_node)
        sys_.prep.process_due()                                            # immediate information actions
        return dict(path=["human"])

    g = StateGraph(AState)
    g.add_node("intake", intake); g.add_node("dispatch", dispatch); g.add_node("aggregate", agg)
    for n in names:
        g.add_node(n, make_specialist(n))
        g.add_edge(n, "aggregate")
    for n, f in dict(forecast=forecast, recommend=recommend, risk_assessment=assess, human=human).items():
        g.add_node(n, f)
    g.add_edge(START, "intake"); g.add_edge("intake", "dispatch")
    g.add_conditional_edges("dispatch", fan_out, names)
    g.add_conditional_edges("aggregate", after_agg, {"dispatch": "dispatch", "forecast": "forecast"})
    g.add_edge("forecast", "recommend"); g.add_edge("recommend", "risk_assessment"); g.add_edge("risk_assessment", "human")
    g.add_edge("human", END)
    return g.compile()


# ----------------------------------------------------------------------------------------------- Workflow B
def build_recovery_graph(sys_):
    ctx = sys_.ctx

    def confirm(s):
        sys_.confirmation.run()
        act = sys_.confirmation.active()
        if not act:
            ended = ctx.gateway.end_recovery("no confirmed disruption active")
            return dict(path=["confirm"], next="end", confirmed=[], flags=dict(ended=ended))
        return dict(path=["confirm"], next="plan", confirmed=[m.meta.msg_id for m in act], flags={})

    def plan(s):
        msgs = [ctx.get(i) for i in s["confirmed"]]
        p = sys_.recovery.plan(msgs)
        dg = ctx.pending_recovery["diag"]
        if not any(d["active"] for d in dg["events"]) and not dg["inactive_links"]:
            ended = ctx.gateway.end_recovery("confirmed disruption no longer active (observed recovery)")
            return dict(path=["recovery_plan"], next="audit", flags=dict(recovered=True, ended=ended))
        return dict(path=["recovery_plan"], next="compliance" if p.solver_status == 0 else "audit",
                    flags=dict(plan=p.meta.msg_id, solver_failed=p.solver_status != 0))

    def compliance(s):
        p = ctx.get(ctx.pending_plan)
        view = RecoveryAgent.compliance_view(p, len(ctx.pending_pdata.links))
        r = sys_.compliance.check(view, ctx.pending_pdata)
        return dict(path=["compliance"], next="safety" if r.approved else "audit", flags=dict(s.get("flags", {}), compliance=r.meta.msg_id,
                                                                                               compliance_rejected=not r.approved))

    def safety(s):
        p = sys_.tamper(ctx.get(ctx.pending_plan)) if sys_.tamper else ctx.get(ctx.pending_plan)
        comp = ctx.get(s["flags"]["compliance"])
        r = sys_.safety.validate_recovery(p, comp, ctx.pending_pdata, ctx.pending_recovery)
        fl = dict(s["flags"])
        if r.approved:
            fl["authorisation"] = sys_.safety.authorise(p, r).meta.msg_id
        else:
            fl["safety_rejected"] = True
        return dict(path=["safety"], next="execute" if r.approved else "audit", flags=fl)

    def execute(s):
        fl = dict(s["flags"])
        ctx.gateway.commit_recovery(ctx.get(fl["authorisation"]), ctx.get(ctx.pending_plan), ctx.pending_pdata, ctx.pending_recovery)
        fl["executed"] = True
        return dict(path=["execute"], flags=fl)

    def audit(s):
        fl = s.get("flags", {})
        p = ctx.get(ctx.pending_plan)
        facts = [f"confirmed: {', '.join(ctx.get(i).node + ' (' + ctx.get(i).basis + ')' for i in s.get('confirmed', []))}"]
        pred = [f"planned unmet next 4 weeks {p.planned_unmet_next:.0f} units (model; not an outcome)"] if p is not None and hasattr(p, "weeks") else []
        rec = "executed" if fl.get("executed") else "ended" if fl.get("ended") else "not executed: " + \
            ("compliance rejected" if fl.get("compliance_rejected") else "safety rejected" if fl.get("safety_rejected") else
             "solver failed" if fl.get("solver_failed") else "no active disruption")
        r = DecisionReport(meta=ctx.meta("audit", evidence=[x for x in [fl.get("plan"), fl.get("compliance"), fl.get("authorisation")] if x] or [f"obs:{ctx.t}"],
                                         tool="audit_template", status="info"),
                           facts=facts, predictions=pred, assumptions=["residual duration branches 0.25/0.5/0.75 (Phase 6)", "Phase 5 cost weights"],
                           recommendation=rec, rejected=[], narrative=f"Workflow B day {ctx.t}: {rec}.", narrative_source="template")
        ctx.put(r)
        return dict(path=["audit"])

    g = StateGraph(BState)
    for n, f in dict(confirm=confirm, recovery_plan=plan, compliance=compliance, safety=safety, execute=execute, audit=audit).items():
        g.add_node(n, f)
    g.add_edge(START, "confirm")
    g.add_conditional_edges("confirm", lambda s: s["next"], {"plan": "recovery_plan", "end": END})
    g.add_conditional_edges("recovery_plan", lambda s: s["next"], {"compliance": "compliance", "audit": "audit"})
    g.add_conditional_edges("compliance", lambda s: s["next"], {"safety": "safety", "audit": "audit"})
    g.add_conditional_edges("safety", lambda s: s["next"], {"execute": "execute", "audit": "audit"})
    g.add_edge("execute", "audit"); g.add_edge("audit", END)
    return g.compile()


# ----------------------------------------------------------------------------------------------- runner
class V7RRunner:
    def __init__(self, world, twin, tables, fc, dur, cfg=None, llm=None, seed=0, network_index=0, fusion_dir=None):
        cfg = cfg or V7RConfig()
        self.world = world
        ex, fm = load_fusion(fusion_dir if fusion_dir is not None else cfg.fusion_dir)
        self.ctx = ctx = V7RContext(cfg=cfg, twin=twin, tables=tables, fc=fc, gen=None, dur=dur, kcap=None,
                                    llm=llm or LLMClient(provider="none"), seed=seed, experts=ex, fusion=fm)
        ctx.gateway = RecoveryGateway(ctx)
        self.prep = PreparednessAgent(ctx, cfg.human_policy, network_index)
        ctx.ledger_status = lambda rid: self.prep.ledger.status.get(rid)
        self.risk = RiskAssessmentAgent(ctx, use_llm=llm is not None)
        self.confirmation = ConfirmationAgent(ctx)
        self.recovery = RecoveryAgent(ctx)
        self.compliance = ComplianceAgent(ctx)
        self.safety = RecoverySafetyAgent(ctx)
        self.recs_by_node, self.inject, self.tamper = {}, {}, None
        self.graph_a = build_proactive_graph(self)
        self.graph_b = build_recovery_graph(self)
        self.trace = []

    def log(self):
        return list(self.ctx.gateway.log) + list(self.prep.gateway.log)

    def cycle(self, t, obs):
        ctx = self.ctx
        ctx.new_cycle(t, obs)
        ctx.state_held = sorted(D.regulatory_holds(ctx.tables, t))
        t1 = time.time()
        a = self.graph_a.invoke(dict(t=t, findings=[], path=[]), config={"recursion_limit": ctx.cfg.recursion_limit})
        t2 = time.time()
        b = self.graph_b.invoke(dict(t=t, path=[], flags={}), config={"recursion_limit": ctx.cfg.recursion_limit})
        rec = dict(t=t, path_a=a.get("path", []), path_b=b.get("path", []), latency_a=t2 - t1, latency_b=time.time() - t2,
                   executed=bool(b.get("flags", {}).get("executed")), messages=list(ctx.cycle_msgs))
        self.trace.append(rec)
        return rec

    def run(self, t0):
        ctx, cfg = self.ctx, self.ctx.cfg
        ctx.t0 = t0
        d0 = t0 + ((HOOK_PHASE - t0) % 7)
        ctx.t0_hook = d0
        t_start = time.time()
        for k in range(cfg.W):
            t = d0 + 7 * k
            if t >= t0 + 7 * cfg.W:
                break
            pol = RecoveryPolicy(ctx.twin, t0, cfg.W, self.log())
            out = self.world.run(pol)
            self.cycle(t, self.world.observe(out, t, pol.snap[t]))
        pol = RecoveryPolicy(ctx.twin, t0, cfg.W, self.log())
        out = self.world.run(pol)
        return dict(out=out, log=self.log(), trace=self.trace, ctx=ctx, policy=pol, runtime=time.time() - t_start,
                    ledger=self.prep.ledger.counts())
