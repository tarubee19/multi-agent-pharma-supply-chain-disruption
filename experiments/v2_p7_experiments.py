"""Phase 7 preliminary ARCHITECTURE experiment (docs/v2/PHASE7_DESIGN.md §12) - not the research evaluation.

    python experiments/v2_p7_experiments.py [--budget SECONDS]     # checkpointed per (case, config); resumable
B0 Phase 6 run_closed_loop (M4) | B1 fixed orchestration | B2 dynamic deterministic | B3 hybrid (LLM from MAPSC_LLM_*,
else the deterministic MOCK LLM - recorded) | B3f hybrid with a failing LLM (fallback demonstration).
"""
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from mapsc.agents_v2.config import OrchestrationConfig  # noqa: E402
from mapsc.agents_v2.llm_config import LLMClient, failing_mock, mock_llm  # noqa: E402
from mapsc.agents_v2.runner import MultiAgentRunner  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel  # noqa: E402
from mapsc.closedloop.engine import ClosedLoopConfig, run_closed_loop  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402  (evaluation side)
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.forecast.scenarios import ScenarioGenerator  # noqa: E402
from mapsc.prescribe import data as D  # noqa: E402

OUT = os.path.join(ROOT, "results/v2/phase7")
CONFIGS = ["B0_phase6_direct", "B1_fixed", "B2_dynamic", "B3_hybrid", "B3f_hybrid_llm_down"]
CASES = [(i, t) for i in range(6) for t in (180, 450)]
_G = {}


def _init():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    _G["fc"] = RiskForecaster.load("results/v2/models/selected")
    _G["gen"] = ScenarioGenerator.load("results/v2/phase4/generator")
    _G["dur"] = DurationModel(pd.read_parquet("data_v2/train/events.parquet"))
    _G["T"] = load_tables("data_v2", "test")


def make_llm(name):
    if name == "B3f_hybrid_llm_down":
        return LLMClient(provider="mock", model="failing-mock", mock_fn=failing_mock)
    env = LLMClient.from_env()
    if env.available:
        return env
    return LLMClient(provider="mock", model="deterministic-mock-v1", mock_fn=mock_llm)


def provenance(ctx):
    ok = tot = 0
    for m in ctx.messages.values():
        if m.kind in ("AuditEvent", "ErrorEvent"):
            continue
        tot += 1
        mt = m.meta
        good = mt.run_id == ctx.run_id and mt.available_at <= mt.cycle and bool(mt.producer) and \
            (bool(mt.tool) or m.kind in ("ComplianceResult",)) and (bool([e for e in mt.evidence if e]) or m.kind == "CoordinatorDecision")
        ok += good
    return ok / max(tot, 1), tot


def routing_checks(ctx):
    """Rule-oracle checks on the trace: evidence cycles must reach diagnosis; empty cycles must not optimise."""
    miss = unnecessary = 0
    for rec in ctx.trace:
        t = rec["t"]
        al = ctx.of_kind("ExtractedAlert", t)
        sig = [s for s in ctx.of_kind("OperationalSignal", t) if s.signal in ("line_stop", "line_restart")]
        evidence = any(a.is_disruption_report or a.is_closure for a in al) or bool(sig)
        if evidence and "diagnose" not in rec["path"]:
            miss += 1
        sched = ((t - ctx.t0_hook) // 7) % ctx.cfg.schedule_weeks == 0
        if not al and not sig and not sched and "plan" in rec["path"]:
            unnecessary += 1
    return miss, unnecessary


def job(args):
    i, t0, name = args
    try:
        if "fc" not in _G:
            _init()
        sid = f"test-{i:05d}"
        tb = {k: v[v.scenario_id == sid] for k, v in _G["T"].items()}
        twin = network_twin("test", i); world = World("test", i)
        kcap = D.build(twin, t0, ({}, {}, {}, {})).links.Kcap.to_numpy()
        t1 = time.time()
        row = dict(i=i, t=t0, config=name)
        if name == "B0_phase6_direct":
            r = run_closed_loop(world, twin, tb, _G["fc"], _G["gen"], _G["dur"], ClosedLoopConfig(seed=1000 * i), t0, kcap)
            out, recs = r["out"], r["recs"]
            row.update(cycles_invoked=len(recs), replans=len(recs), commits=len(r["log"]), tool_calls=None, errors=0,
                       plan_calls=len(recs), forecast_calls=len(recs), scenario_calls=len(recs), diagnose_calls=len(recs),
                       solver_fail=sum(x["solver_status"] != 0 for x in recs), provenance=None, llm=None,
                       pve=[(x["planned_unmet_next"], float(out["product"]["unmet"][:, x["t"]:x["t"] + 28].sum())) for x in recs],
                       unnecessary_commit=_unnec([dict(m=np.array(x["m"]), sigma=np.array(x["sigma"])) for x in recs if x["m"] is not None]))
        else:
            mode = {"B1_fixed": "fixed", "B2_dynamic": "dynamic"}.get(name, "hybrid")
            llm = make_llm(name) if mode == "hybrid" else None
            run = MultiAgentRunner(world, twin, tb, _G["fc"], _G["gen"], _G["dur"], kcap, cfg=OrchestrationConfig(mode=mode), llm=llm, seed=1000 * i)
            r = run.run(t0); out, ctx = r["out"], run.ctx
            paths = [x["path"] for x in r["trace"]]
            cnt = lambda a: sum(p.count(a) for p in paths)
            prov, nmsg = provenance(ctx)
            miss, unn = routing_checks(ctx)
            plans = ctx.of_kind("PlanProposal")
            pve = []
            for p in plans:
                if any(e.plan_hash == p.plan_hash for e in ctx.gateway.records):
                    pve.append((p.planned_unmet_next, float(out["product"]["unmet"][:, p.decision_day:p.decision_day + 28].sum())))
            row.update(cycles_invoked=len(r["trace"]), replans=len(plans), commits=len(r["log"]),
                       tool_calls=sum(x["tool_calls"] for x in r["trace"]), tool_fail=sum(not a.ok for a in ctx.audit),
                       errors=len(ctx.errors), error_samples=[e.error[:160] for e in ctx.errors[:3]],
                       plan_calls=cnt("plan"), forecast_calls=cnt("forecast"), scenario_calls=cnt("scenarios"), diagnose_calls=cnt("diagnose"),
                       coordinator_calls=cnt("coordinator"), graph_steps=sum(len(p) for p in paths),
                       cycles_ended_without_action=sum(p == ["monitor", "coordinator"] for p in paths),
                       compliance_rejections=sum(not c.approved for c in ctx.of_kind("ComplianceResult")),
                       safety_rejections=sum(not s.approved for s in ctx.of_kind("SafetyResult")),
                       discrepancy_warnings=sum(s.signal == "inventory_discrepancy" for s in ctx.of_kind("OperationalSignal")),
                       solver_fail=sum(p.solver_status != 0 for p in plans), provenance=prov, n_messages=nmsg,
                       routing_missed_evidence=miss, routing_unnecessary_plan=unn,
                       decisions_by_source=pd.Series([d.source for d in ctx.decisions]).value_counts().to_dict(),
                       llm=ctx.llm.usage() if mode == "hybrid" else None, llm_config=ctx.llm.describe() if mode == "hybrid" else None,
                       cycle_latency_mean=float(np.mean([x["latency_s"] for x in r["trace"]])), pve=pve,
                       unnecessary_commit=_unnec(ctx.gateway.log),
                       ambiguous_alerts=sum(a.ambiguous for a in ctx.of_kind("ExtractedAlert")),
                       llm_resolutions=sum(e.method == "llm_ranked" for e in ctx.of_kind("EntityResolution")),
                       reports=[dict(t=x.meta.cycle, src=x.narrative_source) for x in ctx.of_kind("DecisionReport")][:3])
        c = world.window_cost(out, t0, 26)
        row.update(completed=True, wall=time.time() - t1, total=c["total"], shortage=c["shortage"], unmet=c["unmet_units"],
                   crit_unmet=c["unmet_critical"], crit_fill=c["critical_fill_rate"])
        return dict(ok=True, row=row)
    except Exception as e:
        import traceback
        return dict(ok=False, row=dict(i=i, t=t0, config=name, completed=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:]))


def _unnec(log):
    n = 0
    for a, b in zip(log, log[1:]):
        if max(np.abs(np.asarray(a["m"]) - np.asarray(b["m"])).max(), np.abs(np.asarray(a["sigma"]) - np.asarray(b["sigma"])).max()) < 0.01:
            n += 1
    return n


def main():
    os.makedirs(f"{OUT}/parts", exist_ok=True)
    dl = time.time() + float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else None
    units = [(i, t, c) for (i, t) in CASES for c in CONFIGS]
    name = lambda u: f"{OUT}/parts/{u[0]:03d}_{u[1]}_{u[2]}.joblib"
    todo = [u for u in units if not os.path.exists(name(u))]
    if todo:
        with Pool(2, initializer=_init) as pool:
            it = pool.imap(job, todo)
            for u in todo:
                if dl and time.time() > dl:
                    break
                r = next(it); joblib.dump(r, name(u))
                print(u, "ok" if r["ok"] else r["row"]["error"], flush=True)
            pool.terminate()
    left = [u for u in units if not os.path.exists(name(u))]
    if left:
        print("partial", len(units) - len(left), "/", len(units)); return
    rows = [joblib.load(name(u))["row"] for u in units]
    pd.DataFrame(rows).to_json(f"{OUT}/rows.json", orient="records", indent=1, default_handler=str)
    print("done", len(rows))


if __name__ == "__main__":
    main()
