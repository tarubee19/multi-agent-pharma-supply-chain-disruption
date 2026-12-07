"""Phase 7 example execution traces (docs/v2/PHASE7.md §traces), extracted from REAL runs of the dynamic multi-agent
system (B2) on test networks. Each trace is selected by what actually happened in a cycle, then rendered from the
recorded messages (no hand-written content).

    python experiments/v2_p7_traces.py     -> results/v2/phase7/traces.json, results/v2/phase7/traces.md
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from mapsc.agents_v2.config import OrchestrationConfig  # noqa: E402
from mapsc.agents_v2.runner import MultiAgentRunner  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.forecast.scenarios import ScenarioGenerator  # noqa: E402
from mapsc.prescribe import data as D  # noqa: E402

OUT = os.path.join(ROOT, "results/v2/phase7")
FC = RiskForecaster.load("results/v2/models/selected"); GEN = ScenarioGenerator.load("results/v2/phase4/generator")
DUR = DurationModel(pd.read_parquet("data_v2/train/events.parquet")); TB = load_tables("data_v2", "test")


def runner(i, t0, W=26, inject=None):
    sid = f"test-{i:05d}"; tb = {k: v[v.scenario_id == sid] for k, v in TB.items()}
    twin = network_twin("test", i); kcap = D.build(twin, t0, ({}, {}, {}, {})).links.Kcap.to_numpy()
    r = MultiAgentRunner(World("test", i), twin, tb, FC, GEN, DUR, kcap, cfg=OrchestrationConfig(mode="dynamic", W=W), seed=1000 * i)
    if inject:
        r.inject_extra = inject
    r.run(t0)
    return r


def render(r, t, title, why):
    ctx = r.ctx
    rec = next(x for x in ctx.trace if x["t"] == t)
    msgs = [ctx.get(m) for m in rec["messages"]]
    lines = []
    for m in msgs:
        k = m.kind
        if k == "ExtractedAlert" and (m.is_disruption_report or m.is_closure or m.ambiguous or m.is_early_warning):
            lines.append(f"[monitoring] alert {m.alert_id} '{m.text[:90]}' -> {m.category}; node={m.resolved_node} "
                         f"candidates={m.candidates} ambiguous={m.ambiguous} status={m.meta.status} (observed day {m.observation_time})")
        elif k == "OperationalSignal":
            lines.append(f"[monitoring] {m.signal} {m.links or ''} {m.detail or ''}")
        elif k == "CoordinatorDecision":
            lines.append(f"[coordinator:{m.source}] -> {m.action}  ({m.reason}); allowed={m.allowed}")
        elif k == "EntityResolution":
            lines.append(f"[diagnosis] entity resolution alert {m.alert_id}: candidates {m.candidates} -> {m.chosen} ({m.method}, conf {m.confidence})")
        elif k == "Diagnosis":
            ev = [f"{e['node']} {e['type']} active={e['active']} observed_loss={e['observed_loss_fact']} est_loss={e['est_loss']}({e['est_source']}) "
                  f"residual_q50={e['residual_days_q25_50_75'][1]}d" for e in m.events][:4]
            lines.append(f"[diagnosis] active={m.active_nodes} inactive_links={m.inactive_links} unresolved_reports={m.unresolved_reports}; " + "; ".join(ev))
        elif k == "RiskForecast":
            top = sorted(((n, p[30]) for n, p in m.probs.items() if n not in m.excluded_active), key=lambda x: -x[1])[:3]
            lines.append(f"[forecasting] Phase 3 F30 top {[(n, round(p, 3)) for n, p in top]}; high_risk={m.high_risk}; "
                         f"max|dF30|={None if m.max_abs_change_30 is None else round(m.max_abs_change_30, 4)}; excluded_active={m.excluded_active}")
        elif k == "ScenarioSet":
            lines.append(f"[scenario] {m.n_scenarios} scenarios ({m.n_branches} diagnosis branches), exp. availability loss {m.exp_avail_loss:.4f}, "
                         f"change vs plan in force {m.change_vs_plan if m.change_vs_plan is None else round(m.change_vs_plan, 4)}; top {m.top[0]['id']} w={m.top[0]['weight']}")
        elif k == "PlanProposal":
            lines.append(f"[planning] LP status {m.solver_status} attempt {m.attempt}: m={np.round(m.m, 2).tolist()} expected cost {m.expected_cost:,.0f}; "
                         f"planned unmet next 4 wk {m.planned_unmet_next:,.0f} (planned){'; extra proposals ' + str(m.extra_allocations) if m.extra_allocations else ''}"
                         f"{'; constraints ' + str(m.constraints_added) if m.constraints_added else ''}")
        elif k == "ComplianceResult":
            lines.append(f"[compliance] approved={m.approved} violations={[v['rule'] + ': ' + v['reason'] for v in m.violations]} warnings={[w['rule'] for w in m.warnings]}")
        elif k == "SafetyResult":
            lines.append(f"[safety] approved={m.approved} failures={m.failures}")
        elif k == "ExecutionAuthorisation":
            lines.append(f"[safety] authorisation issued for plan {m.plan_hash} (day {m.decision_day})")
        elif k == "ExecutionOutcome":
            lines.append(f"[execution gateway] committed plan {m.plan_hash} from day {m.committed_day}; executed {m.executed_actions}")
        elif k == "DecisionReport":
            lines.append(f"[audit:{m.narrative_source}] recommendation: {m.recommendation}")
    return dict(title=title, selection=why, network=r.world.i, cycle=t, path=rec["path"], tool_calls=rec["tool_calls"],
                latency_s=round(rec["latency_s"], 2), lines=lines)


def main():
    traces = []
    runs = {i: runner(i, t0) for i, t0 in ((31, 180), (0, 180), (2, 180), (4, 180), (1, 450), (3, 450))}
    for i, r in runs.items():
        ctx = r.ctx
        for rec in ctx.trace:
            t = rec["t"]; al = ctx.of_kind("ExtractedAlert", t)
            p = rec["path"]
            if not any(x["title"].startswith("1") for x in traces) and p[:3] == ["monitor", "coordinator", "forecast"] and \
                    any(a.is_early_warning for a in al) and not any(a.is_disruption_report for a in al):
                traces.append(render(r, t, "1. Early-warning alert before a disruption", "cycle with early-warning alerts only; coordinator reassessed risk"))
            fc = [m for m in ctx.of_kind("RiskForecast", t)]
            if not any(x["title"].startswith("2") for x in traces) and fc and fc[0].high_risk and rec["executed"]:
                plan = ctx.of_kind("PlanProposal", t)[-1]
                if max(plan.m) > 1.01:
                    traces.append(render(r, t, "2. High-risk supplier requiring preparation", f"forecast high-risk {fc[0].high_risk}; plan raised stock (max m {max(plan.m):.2f})"))
            if not any(x["title"].startswith("3") for x in traces) and any(a.is_disruption_report for a in al) and rec["executed"]:
                dg = ctx.of_kind("Diagnosis", t)
                if dg and dg[0].active_nodes:
                    traces.append(render(r, t, "3. Confirmed (reported) disruption requiring recovery", "disruption report on a network node; diagnosis active; plan executed"))
            if not any(x["title"].startswith("4") for x in traces) and rec["executed"] and t != ctx.trace[0]["t"] and \
                    (any(a.is_disruption_report or a.is_closure for a in al) or ctx.of_kind("OperationalSignal", t)):
                traces.append(render(r, t, "4. New observation that changes an existing plan", "event-driven (unscheduled) re-plan replaced the plan in force"))
            used = {(x.get("network"), x.get("cycle")) for x in traces}
            if not any(x["title"].startswith("5") for x in traces) and ctx.of_kind("EntityResolution", t) and (i, t) not in used:
                traces.append(render(r, t, "5. Ambiguous alert requiring investigation", "ambiguous entity -> coordinator routed to entity resolution"))
    if not any(x["title"].startswith("5") for x in traces):
        traces.append(dict(title="5. Ambiguous alert requiring investigation", selection="no ambiguous in-network alert occurred in the traced runs", lines=[]))
    rr = runner(31, 180, W=1, inject=[dict(product=0, site="MFR-US-01", share=0.3)])
    traces.append(render(rr, rr.ctx.trace[0]["t"], "6. Invalid plan rejected by compliance, then a compliant re-plan",
                         "an out-of-network allocation (product 0 at an unapproved site) injected into the first plan proposal"))
    traces.sort(key=lambda x: x["title"])
    json.dump(traces, open(f"{OUT}/traces.json", "w"), indent=1, default=str)
    md = []
    for x in traces:
        md.append(f"### {x['title']}\n\nNetwork test-{x.get('network', 0):05d}, decision day {x.get('cycle')}; selection: {x['selection']}.  \n"
                  f"Route: `{' -> '.join(x.get('path', []))}`; tool calls {x.get('tool_calls')}; latency {x.get('latency_s')} s\n\n```\n" + "\n".join(x["lines"]) + "\n```\n")
    open(f"{OUT}/traces.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
