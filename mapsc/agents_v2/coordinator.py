"""
Agent A - Coordinator (routing only; it owns no numerical tool).

allowed_actions()  preconditions that hold regardless of who decides: e.g. 'scenarios' only after the current cycle's
                   diagnosis and forecast, 'plan' only after the current scenario set, nothing after the budget.
rule_action()      the deterministic dynamic policy (B2) with explicit materiality thresholds (config.py).
fixed_action()     the fixed sequence (B1).
LLM policy (B3)    the LLM sees a compact structured situation summary and the allowed actions and must answer JSON
                   {"action": <allowed>, "reason": ...}. Invalid / unavailable -> rule_action (recorded 'fallback').
The coordinator can never reach compliance / safety / execution directly: those follow 'plan' on fixed edges.
"""
from __future__ import annotations

import json

from .llm_config import LLMUnavailable, parse_json_choice
from .messages import CoordinatorDecision
from .fallback import rule_action, situation

FIXED = ["diagnose", "forecast", "scenarios", "plan", "audit"]


def allowed_actions(ctx, gs):
    cfg, t = ctx.cfg, ctx.t
    if gs.get("steps", 0) >= cfg.recursion_limit - 8 or ctx.cycle_tool_calls >= cfg.max_tool_calls - 3:
        return ["audit"]
    acts = []
    if gs.get("investigations", 0) < cfg.max_investigations and ctx.diag_cycle != t:
        acts.append("diagnose")
    if ctx.forecast_cycle != t:
        acts.append("forecast")
    if ctx.diag_cycle == t and ctx.forecast_cycle == t and ctx.scen_cycle != t:
        acts.append("scenarios")
    if ctx.scen_cycle == t and gs.get("plan_attempts", 0) < cfg.max_plan_attempts and not gs.get("flags", {}).get("executed"):
        acts.append("plan")
    acts += ["audit", "end"]
    return acts


class Coordinator:
    name = "coordinator"
    SYSTEM = ("You are the Coordinator of a pharmaceutical supply-chain disruption system. You ONLY decide which specialist "
              "runs next. Numerical forecasts, scenarios and plans come from deterministic tools; you never produce numbers. "
              "Prefer not re-optimising when nothing material changed. Answer JSON {\"action\": <one of allowed_actions>, \"reason\": <short>}.")

    def __init__(self, ctx, mode):
        self.ctx, self.mode = ctx, mode

    def decide(self, gs):
        ctx = self.ctx
        allowed = allowed_actions(ctx, gs)
        src, err = "rule", ""
        if self.mode == "fixed":
            done = gs.get("path", [])
            nxt = next((a for a in FIXED if a not in done), "audit")
            if nxt == "plan" and gs.get("flags", {}).get("executed"):
                nxt = "audit"
            action, reason, src = (nxt if nxt in allowed else "audit"), "fixed sequence", "fixed"
        else:
            action, reason = rule_action(ctx, gs, allowed)
            if self.mode == "hybrid":
                sit = situation(ctx, gs, allowed)
                sit["rule_suggestion"] = action
                try:
                    txt = ctx.llm.complete(self.name, "route", self.SYSTEM, json.dumps(sit, default=str))
                    a2, obj = parse_json_choice(txt, "action", set(allowed))
                    action, reason, src = a2, str(obj.get("reason", ""))[:200], "llm"
                except (LLMUnavailable, ValueError, json.JSONDecodeError) as e:
                    src, err = "fallback", str(e)[:160]
        if action not in allowed:                                          # belt and braces
            action, reason, src = "audit", f"action {action} not allowed", "fallback"
        d = CoordinatorDecision(meta=ctx.meta(self.name, evidence=list(ctx.cycle_msgs[-6:]), tool=f"coordinator:{self.mode}",
                                              model_version=json.dumps(ctx.llm.describe()) if src == "llm" else "", status="info"),
                                action=action, allowed=allowed, reason=reason, source=src, llm_error=err)
        ctx.put(d); ctx.decisions.append(d)
        return action
