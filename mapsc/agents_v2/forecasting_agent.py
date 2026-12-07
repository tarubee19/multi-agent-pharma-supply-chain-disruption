"""
Agent D - Risk forecasting (deterministic ML: Phase 3 RiskForecaster, calibrated + monotone probabilities, unchanged).

Never uses an LLM. Diagnosed-active nodes are reported as excluded from ordinary at-risk prediction (Phase 4 sets their
F to 0). Reliability flags: nodes whose signal features are mostly missing ('sparse_evidence'). Materiality versus the
previous forecast (max |dF_30| over eligible nodes) is computed here for the coordinator.
"""
from __future__ import annotations

from .messages import RiskForecast


class ForecastingAgent:
    name = "forecasting"

    def __init__(self, ctx, toolbox):
        self.ctx, self.tb = ctx, toolbox

    def run(self):
        ctx = self.ctx
        active = list(ctx.diag["active_nodes"]) if ctx.diag else (list(ctx.get(ctx.diag_msg).active_nodes) if ctx.diag_msg else [])
        probs, raw, sparse = self.tb.call("forecast_nodes", ctx.t)
        excl = [n for n in active if n in probs]
        elig = {n: p for n, p in probs.items() if n not in excl}
        prev = ctx.get(ctx.forecast_msg)
        change = None
        if prev is not None:
            common = [n for n in elig if n in prev.probs and n not in prev.excluded_active]
            change = max([abs(elig[n][30] - prev.probs[n][30]) for n in common], default=0.0)
        high = sorted(n for n, p in elig.items() if p[30] >= ctx.cfg.high_risk)
        recent = {}
        for a in ctx.of_kind("ExtractedAlert"):
            if a.resolved_node in probs and a.observation_time > ctx.t - 30:
                recent.setdefault(a.resolved_node, []).append(a.alert_id)
        f = RiskForecast(meta=ctx.meta(self.name, evidence=[ctx.diag_msg or "", f"asof:{ctx.t}"], tool="forecast.build_features+RiskForecaster.predict_features",
                                       model_version="phase3:selected", status="predicted"),
                         probs=probs, raw=raw, excluded_active=excl, high_risk=high, max_abs_change_30=change,
                         sparse_evidence=sparse, recent_alerts=recent)
        ctx.prev_forecast_msg = ctx.forecast_msg
        ctx.forecast_msg = ctx.put(f); ctx.forecast_cycle = ctx.t
        return f
