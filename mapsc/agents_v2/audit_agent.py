"""
Agent I - Explanation and audit. Builds a DecisionReport from the cycle's RECORDED messages only, separating facts
(observed reports, line stops, observed losses), predictions (forecasts, scenarios, planned outcomes), assumptions and
recommendations, plus rejected alternatives / validation failures. Template text by default; in hybrid mode the LLM may
rewrite the template, but its narrative is rejected (template kept) if it contains any number not present in the facts.
"""
from __future__ import annotations

import json
import re

from .llm_config import LLMUnavailable
from .messages import DecisionReport

ASSUMPTIONS = ["Scenario weights come from the Phase 4 generator (learned Phase 3 risk) crossed with Phase 6 residual-duration "
               "branches assumed independent of new onsets.",
               "Plan model: Phase 5 LP; its second stage is a planning device - executed recourse between replans is the rule RR.",
               "Compliance uses the simulator's simplified rules, not real-world regulatory compliance.",
               "Planned values are predictions; only simulator outcomes count as achieved."]


class AuditAgent:
    name = "audit"
    SYSTEM = ("You are the Audit agent. Rewrite the given template as a short decision note for a human reviewer. Use ONLY "
              "the facts given; do not add numbers, causes or claims. Keep facts, predictions and recommendations distinct.")

    def __init__(self, ctx, use_llm=False):
        self.ctx, self.use_llm = ctx, use_llm

    def run(self, gs):
        ctx, t = self.ctx, self.ctx.t
        cyc = lambda k: ctx.of_kind(k, t)
        facts, preds, rej = [], [], []
        for a in cyc("ExtractedAlert"):
            if a.is_disruption_report or a.is_closure:
                facts.append(f"alert {a.alert_id} ({a.source}, observed day {a.observation_time}): {a.category} at "
                             f"{a.resolved_node or 'unresolved ' + str(a.candidates)}")
        for s in cyc("OperationalSignal"):
            facts.append(f"{s.signal} {s.links or ''} {s.detail if s.detail else ''}".strip())
        for d in cyc("Diagnosis"):
            for e in d.events:
                if e["active"]:
                    facts.append(f"{e['node']} {e['type']}: observed loss {e['observed_loss_fact']:.2f} (fact); estimated current loss "
                                 f"{e['est_loss']:.2f} ({e['est_source']}); residual duration q50 {e['residual_days_q25_50_75'][1]:.0f} d (uncertain)")
        for f in cyc("RiskForecast"):
            top = sorted(((n, p[30]) for n, p in f.probs.items() if n not in f.excluded_active), key=lambda x: -x[1])[:3]
            preds.append("30-day disruption probability (Phase 3): " + ", ".join(f"{n} {p:.3f}" for n, p in top)
                         + (f"; high-risk: {f.high_risk}" if f.high_risk else ""))
        for s in cyc("ScenarioSet"):
            preds.append(f"{s.n_scenarios} scenarios, expected availability loss {s.exp_avail_loss:.4f}"
                         + (f", change vs plan in force {s.change_vs_plan:+.4f}" if s.change_vs_plan is not None else ""))
        plans = cyc("PlanProposal")
        for p in plans:
            preds.append(f"plan {p.plan_hash} (attempt {p.attempt}): expected cost {p.expected_cost:,.0f}, planned unmet next "
                         f"{self.ctx.cfg.schedule_weeks} wk {p.planned_unmet_next:,.0f} units (planned, not achieved)")
        for c in cyc("ComplianceResult"):
            rej += [f"compliance {v['rule']}: {v['reason']}" for v in c.violations]
        for s in cyc("SafetyResult"):
            rej += [f"safety: {x}" for x in s.failures]
        exe = cyc("ExecutionOutcome")
        if exe:
            p = ctx.get(next(e for e in exe[-1].meta.evidence if ":planning:" in e))
            rec = f"executed plan {exe[-1].plan_hash}: stock multipliers {[round(x, 2) for x in p.m]}"
        else:
            rec = "no new plan executed - the plan in force continues" + (f" ({gs.get('end_reason', '')})" if gs.get("end_reason") else "")
        why = [d.reason for d in ctx.decisions if d.meta.cycle == t]
        template = (f"Day {t}. Facts: {'; '.join(facts) or 'none new'}. Predictions: {'; '.join(preds) or 'none'}. "
                    f"Routing: {' -> '.join(gs.get('path', []))}. Recommendation: {rec}."
                    + (f" Rejected: {'; '.join(rej)}." if rej else ""))
        narrative, src = template, "template"
        if self.use_llm:
            try:
                txt = ctx.llm.complete(self.name, "explain", self.SYSTEM, json.dumps(dict(template=template, facts=facts, predictions=preds)))
                nums = set(re.findall(r"\d+(?:\.\d+)?", txt)); allowed = set(re.findall(r"\d+(?:\.\d+)?", template))
                if txt.strip() and nums <= allowed:
                    narrative, src = txt.strip(), "llm"
                else:
                    src = "llm_rejected_fallback"
            except LLMUnavailable:
                src = "llm_rejected_fallback"
        r = DecisionReport(meta=ctx.meta(self.name, evidence=list(ctx.cycle_msgs), tool="audit_template" + ("+llm" if src == "llm" else ""), status="info"),
                           facts=facts, predictions=preds, assumptions=ASSUMPTIONS, recommendation=rec, rejected=rej,
                           narrative=narrative + f" Why: {' | '.join(why)}", narrative_source=src)
        ctx.put(r)
        return r
