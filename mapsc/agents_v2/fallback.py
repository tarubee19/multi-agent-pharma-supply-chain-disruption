"""
Phase 7 - deterministic routing policy (B2) and the situation summary shown to an LLM coordinator (B3).
This is also the fallback whenever the LLM is unavailable, times out or answers outside the allowed actions.
"""
from __future__ import annotations


def _flags(ctx):
    t = ctx.t
    al = ctx.of_kind("ExtractedAlert", t)
    sig = ctx.of_kind("OperationalSignal", t)
    er = {m.alert_id for m in ctx.of_kind("EntityResolution")}
    first = ctx.plan_in_force is None and not ctx.of_kind("PlanProposal")
    sched = ((t - ctx.t0_hook) // 7) % ctx.cfg.schedule_weeks == 0
    return dict(
        n_alerts=len(al),
        ambiguous=[a.alert_id for a in al if a.ambiguous and a.alert_id not in er],
        disruption_reports=[a.alert_id for a in al if a.is_disruption_report],
        closures=[a.alert_id for a in al if a.is_closure],
        early_warnings=[a.alert_id for a in al if a.is_early_warning],
        line_signals=[s.signal for s in sig if s.signal in ("line_stop", "line_restart")],
        discrepancy=[s.detail.get("rel_gap") for s in sig if s.signal == "inventory_discrepancy"],
        scheduled=bool(sched), first_cycle=first)


def material(ctx):
    """Materiality of what was computed this cycle versus the plan in force (explicit thresholds)."""
    cfg = ctx.cfg
    fc = ctx.get(ctx.forecast_msg) if ctx.forecast_cycle == ctx.t else None
    prev = ctx.get(ctx.prev_forecast_msg)
    risk = False
    if fc is not None:
        risk = (fc.max_abs_change_30 is None or fc.max_abs_change_30 >= cfg.risk_delta
                or (prev is not None and set(fc.high_risk) != set(prev.high_risk)))
    plan = ctx.get(ctx.plan_in_force)
    d_now = ctx.get(ctx.diag_msg) if ctx.diag_cycle == ctx.t else None
    active_changed = False
    if d_now is not None:
        plan_diag = None
        if plan is not None:
            plan_diag = next((ctx.get(e) for e in plan.meta.evidence if e and ":diagnosis:" in e), None)
        active_changed = plan_diag is None or set(d_now.active_nodes) != set(plan_diag.active_nodes) or \
            set(d_now.inactive_links) != set(plan_diag.inactive_links)
    sc = ctx.get(ctx.scen_msg) if ctx.scen_cycle == ctx.t else None
    scen = sc is not None and (sc.change_vs_plan is None or abs(sc.change_vs_plan) >= cfg.scen_delta)
    return dict(risk=risk, scen=scen, active_changed=active_changed)


def situation(ctx, gs, allowed):
    f, m = _flags(ctx), material(ctx)
    return dict(cycle=ctx.t, allowed_actions=allowed, done_this_cycle=gs.get("path", []),
                new_alerts=f["n_alerts"], ambiguous_alerts=len(f["ambiguous"]), disruption_reports=len(f["disruption_reports"]),
                closures=len(f["closures"]), early_warnings=len(f["early_warnings"]), line_signals=f["line_signals"],
                inventory_discrepancy=f["discrepancy"], scheduled_review=f["scheduled"], plan_in_force=ctx.plan_in_force is not None,
                material_risk_change=m["risk"], material_scenario_change=m["scen"], diagnosed_active_set_changed=m["active_changed"],
                last_compliance_rejected=bool(gs.get("flags", {}).get("compliance_rejected")),
                budgets=dict(tool_calls=ctx.cycle_tool_calls, investigations=gs.get("investigations", 0), plan_attempts=gs.get("plan_attempts", 0)))


def rule_action(ctx, gs, allowed):
    t = ctx.t
    f, m = _flags(ctx), material(ctx)
    fl = gs.get("flags", {})
    diag_done, fc_done, sc_done = ctx.diag_cycle == t, ctx.forecast_cycle == t, ctx.scen_cycle == t
    evidence = bool(f["disruption_reports"] or f["closures"] or f["line_signals"])
    trigger = evidence or f["scheduled"] or f["first_cycle"] or bool(f["discrepancy"])

    def ok(a):
        return a in allowed
    if allowed == ["audit"]:
        return "audit", "budget exhausted - keep the plan in force"
    if fl.get("executed"):
        return "audit", "plan executed - record and explain"
    if fl.get("safety_rejected"):
        return "audit", "safety rejected the plan - keep the plan in force"
    if fl.get("compliance_rejected"):
        return ("plan", "re-plan with the compliance rejections as constraints") if ok("plan") else ("audit", "compliance rejected; attempts exhausted")
    if f["ambiguous"] and not diag_done and ok("diagnose"):
        return "diagnose", f"entity resolution for ambiguous alerts {f['ambiguous'][:5]}"
    if (evidence or f["scheduled"] or f["first_cycle"]) and not diag_done and ok("diagnose"):
        return "diagnose", "new disruption evidence / scheduled review: diagnose the current state"
    if not fc_done and ok("forecast") and (trigger or f["early_warnings"]):
        return "forecast", "reassess supplier risk (" + ("early warnings" if f["early_warnings"] and not trigger else "trigger") + ")"
    if fc_done and not sc_done:
        need = f["scheduled"] or f["first_cycle"] or m["risk"] or m["active_changed"] or evidence or bool(f["discrepancy"])
        if need:
            if not diag_done and ok("diagnose"):
                return "diagnose", "scenario update needs the current diagnosis"
            if ok("scenarios"):
                return "scenarios", "material risk / evidence change: update scenarios"
        return ("audit" if f["n_alerts"] or f["line_signals"] else "end"), "risk change not material - no scenario update"
    if sc_done and ok("plan"):
        if f["scheduled"] or f["first_cycle"] or m["scen"] or m["active_changed"] or evidence or ctx.plan_in_force is None:
            return "plan", "material scenario change / evidence / scheduled re-plan"
        return "audit", "scenario change not material - keep the plan in force"
    if f["n_alerts"] or f["line_signals"]:
        return "audit", "nothing material - record only"
    return "end", "no new information"
