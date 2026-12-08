"""
Phase 7R - targeted end-to-end run of the two-workflow architecture (docs/v2/PHASE7R_DESIGN.md §9).

Cases: the 12 Phase 7 cases (test networks 0-5 x t0 in {180, 450}, 26 weeks), identical worlds. Configurations:
    M0_default     default v1 buyer, no decisions (computed here)
    R_none         Workflow A + B, simulated human rejects every recommendation
    R_high_risk    ... accepts high-risk recommendations
    R_all          ... accepts every recommendation
The Phase 7 baselines (B0 Phase 6 closed loop, B2 dynamic agents) are read from results/v2/phase7/rows.json - not rerun.
Descriptive only: 12 cases cannot establish superiority.

    python experiments/v7r_workflows.py   -> results/v7r/workflows/rows.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.agents_v2.config import V7RConfig  # noqa: E402
from mapsc.agents_v2.graph_v7r import V7RRunner  # noqa: E402
from mapsc.agents_v2.recovery_exec import RecoveryPolicy  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402

CASES = [(i, t) for i in range(6) for t in (180, 450)]
CONFIGS = ["M0_default", "R_none", "R_high_risk", "R_all"]
OUT = "results/v7r/workflows"
_G = {}


def _init():
    import torch
    torch.set_num_threads(1)
    _G["T"] = load_tables("data_v2", "test")
    _G["fc"] = RiskForecaster.load("results/v2/models/selected")
    _G["dur"] = DurationModel(pd.read_parquet("data_v2/train/events.parquet"))


def job(args):
    i, t0, name = args
    try:
        sid = f"test-{i:05d}"
        tb = {k: v[v.scenario_id == sid] for k, v in _G["T"].items()}
        twin = network_twin("test", i); world = World("test", i)
        row = dict(i=i, t=t0, config=name)
        t1 = time.time()
        if name == "M0_default":
            out = world.run(RecoveryPolicy(twin, t0, 26, []))
            row.update(world.window_cost(out, t0, 26)); row["wall"] = time.time() - t1
            return row
        pol = name.split("_", 1)[1]
        r = V7RRunner(world, twin, tb, _G["fc"], _G["dur"], cfg=V7RConfig(human_policy=pol), network_index=i)
        res = r.run(t0); ctx = r.ctx; out = res["out"]
        row.update(world.window_cost(out, t0, 26)); row["wall"] = time.time() - t1
        F = ctx.of_kind("SpecialistFinding")
        f1 = {}
        for f in F:
            f1.setdefault((f.meta.cycle, f.round), []).append(f)
        overlap = [max(x.started_at for x in v) < min(x.finished_at for x in v) for k, v in f1.items() if k[1] == 1 and len(v) > 1]
        conf = ctx.of_kind("ConfirmedDisruption")
        first_conf = {}
        for c in conf:
            first_conf.setdefault(c.node, (c.meta.cycle, c.first_observed, c.basis))
        reps = ctx.of_kind("RiskReport")
        lead = []
        for n, (cyc, fo, basis) in first_conf.items():
            warn = [x.meta.cycle for x in reps if x.node == n and x.risk_level in ("high", "elevated") and x.meta.cycle < cyc]
            lead.append(dict(node=n, confirmed_cycle=cyc, basis=basis, first_warning=min(warn) if warn else None,
                             lead_days=(cyc - min(warn)) if warn else None))
        rec_entries = [e for e in r.ctx.gateway.log if e["kind"] == "recovery"]
        first_c = min((c.meta.cycle for c in conf), default=None)
        plans = ctx.of_kind("RecoveryPlanProposal")
        pve = []
        for p in plans:
            if any(e["plan_hash"] == p.plan_hash for e in rec_entries):
                d = p.decision_day
                pve.append((p.planned_unmet_next, float(out["product"]["unmet"][:, d:d + 28].sum())))
        prov_ok = sum(1 for m in ctx.messages.values() if m.meta.available_at <= m.meta.cycle and m.meta.producer and (m.meta.evidence or m.kind in ("CoordinatorDecision",)))
        row.update(cycles=len(res["trace"]), specialist_findings=sum(1 for f in F if f.round == 1), followup_findings=sum(1 for f in F if f.round == 2),
                   specialist_failures=sum(1 for f in F if f.status != "ok"), parallel_overlap_share=float(np.mean(overlap)) if overlap else None,
                   latency_a=float(np.mean([x["latency_a"] for x in res["trace"]])), latency_b=float(np.mean([x["latency_b"] for x in res["trace"]])),
                   reports=len(reps), report_levels=pd.Series([x.risk_level for x in reps]).value_counts().to_dict(),
                   contradictions=sum(len(x.contradictions) for x in reps), reports_llm=sum(x.narrative_source != "template" for x in reps),
                   ledger=res["ledger"], confirmations=len(conf), confirmation_basis=pd.Series([c.basis for c in conf]).value_counts().to_dict(),
                   early_warning=lead, recovery_plans=len(plans), recovery_executed=len(rec_entries),
                   compliance_rejections=sum(not c.approved for c in ctx.of_kind("ComplianceResult")),
                   safety_rejections=sum(not s.approved for s in ctx.of_kind("SafetyResult")),
                   recovery_before_confirmation=sum(1 for e in rec_entries if first_c is None or e["day"] < first_c),
                   preparedness_entries=len(r.prep.gateway.log), pve=pve, errors=[e.error[:150] for e in ctx.errors][:3],
                   provenance=prov_ok / max(len(ctx.messages), 1), n_messages=len(ctx.messages))
        return row
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(i=i, t=t0, config=name, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(i, t, c) for (i, t) in CASES for c in CONFIGS]
    rows = []
    with Pool(2, initializer=_init) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(time.strftime("%H:%M:%S"), r["i"], r["t"], r["config"], round(r.get("total", float("nan")) / 1e6, 3) if "total" in r else r.get("error"),
                  r.get("ledger"), r.get("recovery_executed"), flush=True)
            json.dump(rows, open(f"{OUT}/rows.json", "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()
