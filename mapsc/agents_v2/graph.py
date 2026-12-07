"""
Phase 7 - LangGraph workflow (one invocation per decision cycle).

    START -> monitor -> coordinator -?-> {diagnose | forecast | scenarios | plan | audit | END}
    diagnose / forecast / scenarios -> coordinator                     (feedback loop, bounded)
    plan -> compliance -?-> {safety (approved) | coordinator (rejected: bounded re-plan)}
    safety -?-> {execute (authorised) | coordinator (rejected)}
    execute -> audit -> END ;  audit -> END
Compliance -> safety -> execute is a fixed deterministic chain that only 'plan' can enter; the gateway in `execute`
refuses anything without a valid single-use authorisation for the current state.
"""
from __future__ import annotations

import time

from langgraph.graph import END, START, StateGraph

from .state import BudgetExceeded, GraphState


def build_graph(sys_):
    ctx = sys_.ctx

    def _step(gs, name):
        return dict(path=gs.get("path", []) + [name], steps=gs.get("steps", 0) + 1)

    def _safe(agent_name, fn, gs, name):
        out = _step(gs, name)
        for attempt in (0, 1):                                            # bounded retry (1)
            try:
                fn(); return out
            except BudgetExceeded as e:
                ctx.log_error(agent_name, e); break
            except Exception as e:                                        # noqa: BLE001 - recorded, never silent
                ctx.log_error(agent_name, f"{type(e).__name__}: {e}", retry=attempt)
                if attempt == 1:
                    break
        out["flags"] = dict(gs.get("flags", {}), **{f"{name}_failed": True})
        return out

    def monitor(gs):
        sys_.timer["monitor"] = time.time()
        return _safe("monitoring", sys_.monitoring.run, gs, "monitor")

    def coordinator(gs):
        out = _step(gs, "coordinator")
        a = sys_.coordinator.decide(gs)
        out["next"] = a
        return out

    def diagnose(gs):
        out = _safe("diagnosis", sys_.diagnosis.run, gs, "diagnose")
        out["investigations"] = gs.get("investigations", 0) + 1
        return out

    def forecast(gs):
        return _safe("forecasting", sys_.forecasting.run, gs, "forecast")

    def scenarios(gs):
        return _safe("scenario", sys_.scenario.run, gs, "scenarios")

    def plan(gs):
        fl = dict(gs.get("flags", {}))
        rej = fl.pop("rejected_links", {"blocked": [], "held": []})
        fl.pop("compliance_rejected", None)
        attempt = gs.get("plan_attempts", 0) + 1
        out = _step(gs, "plan")
        out["plan_attempts"] = attempt
        try:
            sys_.planning.run(blocked_links=rej["blocked"], held_links=rej["held"], attempt=attempt,
                              extra_allocations=sys_.inject_extra if attempt == 1 else ())
        except Exception as e:                                            # noqa: BLE001
            ctx.log_error("planning", f"{type(e).__name__}: {e}")
            fl["plan_failed"] = True
        out["flags"] = fl
        return out

    def compliance(gs):
        out = _step(gs, "compliance")
        fl = dict(gs.get("flags", {}))
        p = ctx.get(ctx.pending_plan)
        if p is None or fl.get("plan_failed"):
            fl["safety_rejected"] = True; out["flags"] = fl; out["next"] = "coordinator"; return out
        r = sys_.compliance.check(p, ctx.pending_pdata)
        if r.approved:
            out["next"] = "safety"
        else:
            fl["compliance_rejected"] = True
            fl["rejected_links"] = dict(blocked=sorted({v["link"] for v in r.violations if v["rule"] == "R3_inactive_line" and v["link"] is not None}),
                                        held=sorted({v["link"] for v in r.violations if v["rule"] == "R2_regulatory_hold" and v["link"] is not None}))
            if sys_.inject_extra:
                sys_.inject_extra = []                                    # a rejected out-of-network proposal is dropped
            out["next"] = "coordinator"
        fl["compliance_msg"] = r.meta.msg_id
        out["flags"] = fl
        return out

    def safety(gs):
        out = _step(gs, "safety")
        fl = dict(gs.get("flags", {}))
        p = sys_.tamper(ctx.get(ctx.pending_plan)) if sys_.tamper else ctx.get(ctx.pending_plan)
        comp = ctx.get(fl.get("compliance_msg"))
        r = sys_.safety.validate(p, comp, ctx.pending_pdata)
        if r.approved:
            fl["authorisation"] = sys_.safety.authorise(p, r).meta.msg_id
            out["next"] = "execute"
        else:
            fl["safety_rejected"] = True
            out["next"] = "coordinator"
        out["flags"] = fl
        return out

    def execute(gs):
        out = _step(gs, "execute")
        fl = dict(gs.get("flags", {}))
        auth = ctx.get(fl.get("authorisation"))
        p = ctx.get(ctx.pending_plan)
        ctx.gateway.commit(auth, p, ctx.pending_pdata)
        ctx.plan_in_force, ctx.plan_pdata, ctx.last_plan_cycle = ctx.pending_plan, ctx.pending_pdata, ctx.t
        fl["executed"] = True
        out["flags"] = fl
        return out

    def audit(gs):
        out = _step(gs, "audit")
        sys_.audit.run(dict(gs, **out))
        out["end_reason"] = gs.get("end_reason") or "audited"
        return out

    g = StateGraph(GraphState)
    for n, f in dict(monitor=monitor, coordinator=coordinator, diagnose=diagnose, forecast=forecast, scenarios=scenarios,
                     plan=plan, compliance=compliance, safety=safety, execute=execute, audit=audit).items():
        g.add_node(n, f)
    g.add_edge(START, "monitor")
    g.add_edge("monitor", "coordinator")
    g.add_conditional_edges("coordinator", lambda s: s["next"],
                            {"diagnose": "diagnose", "forecast": "forecast", "scenarios": "scenarios", "plan": "plan",
                             "audit": "audit", "end": END})
    for n in ("diagnose", "forecast", "scenarios"):
        g.add_edge(n, "coordinator")
    g.add_edge("plan", "compliance")
    g.add_conditional_edges("compliance", lambda s: s["next"], {"safety": "safety", "coordinator": "coordinator"})
    g.add_conditional_edges("safety", lambda s: s["next"], {"execute": "execute", "coordinator": "coordinator"})
    g.add_edge("execute", "audit")
    g.add_edge("audit", END)
    return g.compile()
