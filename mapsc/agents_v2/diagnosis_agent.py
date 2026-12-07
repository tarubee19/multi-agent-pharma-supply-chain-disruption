"""
Agent C - Diagnosis and entity resolution (hybrid: deterministic resolver + Phase 6 PIML diagnosis; optional LLM only
ranks ambiguous candidates that the deterministic resolver produced).

Outputs EntityResolution messages and one Diagnosis message separating observed facts (observed loss, reports,
inactive lines), estimates (PIML / prior current loss) and uncertainty (residual-duration branches, unresolved reports).
LLM-ranked entities enter the diagnosis only as 'uncertain' events (confidence 0.5) and are always labelled as such.
"""
from __future__ import annotations

from .messages import Diagnosis, EntityResolution


class DiagnosisAgent:
    name = "diagnosis"

    def __init__(self, ctx, toolbox, use_llm=False):
        self.ctx, self.tb, self.use_llm = ctx, toolbox, use_llm
        self.resolved = {}                                        # alert_id -> EntityResolution (per run)

    def run(self):
        ctx = self.ctx
        extra = []
        for a in [m for m in ctx.of_kind("ExtractedAlert", ctx.t) if m.ambiguous and m.alert_id not in self.resolved]:
            chosen, method, conf = None, "unresolved", 0.0
            if a.resolved_node is not None:
                chosen, method, conf = a.resolved_node, "deterministic_elimination", a.resolution_confidence
            elif self.use_llm and a.llm_interpretation and a.llm_interpretation.get("candidate") in a.candidates:
                chosen, method, conf = a.llm_interpretation["candidate"], "llm_ranked", 0.5
            er = EntityResolution(meta=ctx.meta(self.name, evidence=[a.meta.msg_id, f"alert:{a.alert_id}"], tool="resolve_text" + ("+llm" if method == "llm_ranked" else ""),
                                                available_at=a.observation_time, status="uncertain" if conf < 1 else "confirmed"),
                                  alert_id=a.alert_id, candidates=a.candidates, chosen=chosen, method=method, confidence=conf)
            ctx.put(er); self.resolved[a.alert_id] = er
            if method == "llm_ranked" and a.family == "event_report":
                extra.append(dict(node=chosen, type=a.category if a.category != "unknown" else "unknown", onset_reported=a.event_time or a.observation_time,
                                  observed_at=a.observation_time, alert_ids=[a.alert_id], confidence=0.5, closed_reported=None))
        state = self.tb.call("build_cycle_state", extra)
        dg = self.tb.call("run_diagnosis", state)
        ctx.state, ctx.diag = state, dg
        ev = [f"alert:{x}" for e in state.events for x in e.get("alert_ids", [])][:50]
        d = Diagnosis(meta=ctx.meta(self.name, evidence=ev + [f"obs:{ctx.t}"], tool="closedloop.diagnosis.diagnose(PIML)",
                                    model_version=f"diagnosis={ctx.cfg.diagnosis_mode}", status="estimated"),
                      events=[dict(node=e["node"], type=e["type"], type_known=e["type_known"], onset_reported=e["onset_reported"],
                                   observed_at=e["observed_at"], observed_loss_fact=round(e["observed_loss"], 4),
                                   est_loss=round(e["est_loss"], 4), est_source="piml" if e["est_loss_piml"] == e["est_loss_piml"] else "type_prior",
                                   residual_days_q25_50_75=[round(x, 1) for x in e["residual_q"]], active=e["active"], confidence=e["confidence"])
                              for e in dg["events"]],
                      active_nodes=list(dg["active_nodes"]), inactive_links=list(dg["inactive_links"]),
                      unresolved_reports=len(state.unresolved_reports), state_digest=state.digest(), n_branches=len(dg["branches"]))
        ctx.diag_msg = ctx.put(d); ctx.diag_cycle = ctx.t
        return d
