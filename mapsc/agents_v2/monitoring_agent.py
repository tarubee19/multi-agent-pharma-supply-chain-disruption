"""
Agent B - Monitoring and information extraction (deterministic parsing + optional LLM interpretation of ambiguous text).

Processes only alerts whose observation_time lies in (last processed cycle, t] - the as-of boundary - using observable
columns only. Drops duplicates (reposts, already-processed ids). Classifies each alert (disruption report, closure,
early warning, out-of-network), resolves the entity from TEXT (Phase 3 resolver) to in-network candidates and flags
ambiguity. Operational signals: line stops / restarts (hook snapshot) and planned-vs-observed inventory discrepancy.
The optional LLM may only pick one of the deterministic candidate nodes (or 'unknown'); its pick is marked uncertain.
"""
from __future__ import annotations

import json

import numpy as np

from .llm_config import LLMUnavailable, parse_json_choice
from .messages import ExtractedAlert, OperationalSignal

EARLY_FAMILIES = {"rumour", "regulatory", "quality", "financial", "external", "operational", "planned", "lagging"}
CLOSURE_CATS = {"investigation_closed", "inspection_closed"}
SUPPLY_TYPES = {"quality_failure", "regulatory_action", "api_shortage", "natural_disaster", "logistics_disruption",
                "discontinuation", "unknown"}
INITIAL_LOOKBACK = 28


class MonitoringAgent:
    name = "monitoring"
    SYSTEM = ("You are the Monitoring agent of a pharmaceutical supply-chain decision system. You interpret ONE ambiguous "
              "alert. Choose the affected site ONLY from the candidate list, or 'unknown'. Never invent sites, dates, "
              "probabilities or quantities. Reply with JSON {\"candidate\": ..., \"event_type\": ..., \"reason\": ...}.")

    def __init__(self, ctx, toolbox, use_llm=False):
        self.ctx, self.tb, self.use_llm = ctx, toolbox, use_llm
        self.last_t = None

    def run(self):
        ctx = self.ctx; t = ctx.t
        lo = (t - INITIAL_LOOKBACK - 1) if self.last_t is None else self.last_t
        if self.last_t is None:                                  # older backlog: known history, not new information
            old = self.tb.call("alerts_asof", -10 ** 6, lo)
            ctx.processed_alerts.update(int(x) for x in old.alert_id)
        a = self.tb.call("alerts_asof", lo, t)
        self.last_t = t
        out, dups = [], 0
        resolved_cache = {}
        for r in a.itertuples():
            aid = int(r.alert_id)
            if aid in ctx.processed_alerts or (r.duplicate_of == r.duplicate_of and r.duplicate_of is not None):
                dups += 1; ctx.processed_alerts.add(aid); continue
            ctx.processed_alerts.add(aid)
            key = (str(r.entity_text), str(r.entity_type))
            if key not in resolved_cache:
                resolved_cache[key] = self.tb.call("resolve_text", *key) if len(resolved_cache) < 6 else _resolve_local(ctx, *key)
            node, conf, cands = resolved_cache[key]
            in_net = node is not None or len(cands) > 0
            ambiguous = (node is None and len(cands) > 1) or (node is not None and conf < 1.0)
            fam, cat = str(r.family), str(r.reported_category)
            msg = ExtractedAlert(
                meta=ctx.meta(self.name, evidence=[f"alert:{aid}"], tool="alerts_asof+resolve_text", available_at=int(r.observation_time),
                              status="uncertain" if (ambiguous or fam == "rumour" or str(r.status) in ("emerging", "forecast")) else "confirmed"),
                alert_id=aid, family=fam, category=cat, source=str(r.source), text=str(r.text)[:300], entity_text=str(r.entity_text),
                entity_type=str(r.entity_type), status_reported=str(r.status),
                event_time=None if r.event_time != r.event_time else int(r.event_time), observation_time=int(r.observation_time),
                candidates=list(cands), resolved_node=node, resolution_confidence=float(conf), in_network=in_net, ambiguous=ambiguous,
                is_disruption_report=(fam == "event_report" and cat in SUPPLY_TYPES and in_net),
                is_early_warning=(fam in EARLY_FAMILIES and cat not in CLOSURE_CATS and in_net),
                is_closure=(cat in CLOSURE_CATS and in_net))
            if ambiguous and self.use_llm and len(cands) > 1:
                msg.llm_interpretation = self._interpret(msg)
            ctx.put(msg); out.append(msg)
        sig = self._signals()
        return dict(alerts=out, duplicates=dups, signals=sig)

    def _interpret(self, m):
        prompt = json.dumps(dict(text=m.text, entity_text=m.entity_text, family=m.family, category=m.category, candidates=m.candidates))
        try:
            txt = self.ctx.llm.complete(self.name, "interpret_alert", self.SYSTEM, prompt)
            cand, obj = parse_json_choice(txt, "candidate", set(m.candidates) | {"unknown"})
            return dict(candidate=cand, event_type=str(obj.get("event_type", "unknown"))[:40], reason=str(obj.get("reason", ""))[:200],
                        source="llm", accepted_as="uncertain")
        except (LLMUnavailable, ValueError, json.JSONDecodeError) as e:
            return dict(candidate="unknown", source="fallback", error=str(e)[:120])

    def _signals(self):
        ctx = self.ctx; snap = ctx.obs["snapshot"]; out = []
        act = np.asarray(snap["active"], bool)
        if ctx.prev_active is not None:
            stop = [int(l) for l in np.where(ctx.prev_active & ~act)[0]]
            back = [int(l) for l in np.where(~ctx.prev_active & act)[0]]
            for kind, ls in (("line_stop", stop), ("line_restart", back)):
                if ls:
                    s = OperationalSignal(meta=ctx.meta(self.name, evidence=[f"obs:{ctx.t}"], tool="hook_snapshot", status="confirmed"),
                                          signal=kind, links=ls)
                    ctx.put(s); out.append(s)
        ctx.prev_active = act.copy()
        plan = ctx.get(ctx.plan_in_force)                         # planned vs observed inventory (observable fact)
        if plan is not None and ctx.plan_pdata is not None and getattr(ctx.plan_pdata, "_planned_I", None) is not None:
            k = (ctx.t - plan.decision_day) // 7
            path = ctx.plan_pdata._planned_I
            if 1 <= k <= path.shape[1]:
                planned = path[:, k - 1]; obsI = np.asarray(snap["inventory"], float)
                gap = (obsI.sum() - planned.sum()) / max(planned.sum(), 1e-9)
                if abs(gap) > ctx.cfg.discrepancy_rel:
                    s = OperationalSignal(meta=ctx.meta(self.name, evidence=[plan.meta.msg_id, f"obs:{ctx.t}"], tool="plan_vs_observed", status="confirmed"),
                                          signal="inventory_discrepancy", products=list(range(len(planned))),
                                          detail=dict(planned_total=float(planned.sum()), observed_total=float(obsI.sum()), rel_gap=float(gap),
                                                      weeks_after_plan=int(k), plan=plan.plan_hash,
                                                      warning="planned improvement is not an executed improvement"))
                    ctx.put(s); out.append(s)
        return out


def _resolve_local(ctx, text, etype):
    from .tools import resolve_text
    return resolve_text(ctx, text, etype)
