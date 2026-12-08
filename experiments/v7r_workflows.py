"""
Phase 7R - targeted end-to-end run of the two-workflow architecture (docs/v2/PHASE7R_DESIGN.md §9).

Cases: the 12 Phase 7 cases (test networks 0-5 x t0 in {180, 450}, 26 weeks), identical worlds. Configurations:
    M0_default     default v1 buyer, no decisions (computed here)
    R_none         Workflow A + B, simulated human rejects every recommendation
    R_high_risk    ... accepts high-risk recommendations
    R_all          ... accepts every recommendation
The Phase 7 baselines (B0 Phase 6 closed loop, B2 dynamic agents) are read from results/v2/phase7/rows.json - not rerun.
Runtime: final Phase 7R configuration (Phase 3 is the only probability source; no fusion; template reports - no LLM).
Early warning is evaluated against the TRUE onsets of the simulated world (evaluation only; agents never see them).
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
EW_WINDOW = 60          # a warning counts only if issued within 60 days BEFORE the true onset
WARN_LEVELS = ("high", "elevated")   # report levels defined on the Phase 3 F_30 (>= 0.10 high, >= 0.066 elevated)
CONFIGS = ["M0_default", "R_none", "R_high_risk", "R_all"]
OUT = "results/v7r/workflows"
_G = {}


def _init():
    import torch
    torch.set_num_threads(1)
    _G["T"] = load_tables("data_v2", "test")
    _G["fc"] = RiskForecaster.load("results/v2/models/selected")
    _G["dur"] = DurationModel(pd.read_parquet("data_v2/train/events.parquet"))


def true_onsets(sc, twin):
    """EVALUATION ONLY (hidden truth): supply-event onsets per network node. Regional events apply to every node of
    the region; a line discontinuation ('LINK-l') is attributed to the link's manufacturer."""
    region = {m["node_id"]: m["region"] for m in twin["manufacturers"]} | {a["node_id"]: a["region"] for a in twin["api_suppliers"]}
    out = []
    for e in sc["events"]:
        if e.get("category") != "supply":
            continue
        n = e["node"]
        if n.startswith("REGION-"):
            nodes = [k for k, r in region.items() if r == n.split("-", 1)[1]]
        elif n.startswith("LINK-"):
            nodes = [twin["manufacturers"][twin["links"][int(n.split("-")[1])]["mfr"]]["node_id"]]
        else:
            nodes = [n] if n in region else []
        for k in nodes:
            out.append(dict(node=k, type=e["type"], start=int(e["start"]), end=None if e.get("end") is None else int(e["end"])))
    return out


def early_warning_eval(ctx, sc, twin, first, last):
    """Warnings = RiskReports at level high / elevated. An onset counts as WARNED only if a warning for its node was
    issued in [onset - 60, onset). Classes: already_active (onset before the first cycle: no warning possible),
    missed, warned, ambiguous (every qualifying warning was issued while ANOTHER true event was already active at the
    node, so the warning may reflect that event). Evaluated for (a) confirmed disruptions and (b) all true onsets
    inside the window. Also: share of warnings followed by an onset at that node within 60 days."""
    warn = {}
    for r in ctx.of_kind("RiskReport"):
        if r.risk_level in WARN_LEVELS:
            warn.setdefault(r.node, set()).add(r.meta.cycle)
    ev = true_onsets(sc, twin)

    def active_other(node, day, onset):
        return any(e["node"] == node and e["start"] != onset and e["start"] <= day and (e["end"] is None or day < e["end"]) for e in ev)

    def classify(node, onset):
        if onset < first:
            return dict(cls="already_active", lead_days=None)
        ws = sorted(c for c in warn.get(node, ()) if onset - EW_WINDOW <= c < onset)
        if not ws:
            return dict(cls="missed", lead_days=None)
        clean = [c for c in ws if not active_other(node, c, onset)]
        if not clean:
            return dict(cls="ambiguous", lead_days=onset - ws[0], warning_days=ws)
        return dict(cls="warned", lead_days=onset - clean[0], warning_days=ws)
    conf = []
    seen = set()
    for c in ctx.of_kind("ConfirmedDisruption"):
        if c.node in seen:
            continue
        seen.add(c.node)
        cand = [e for e in ev if e["node"] == c.node and e["start"] <= c.meta.cycle]
        onset = max(e["start"] for e in cand) if cand else None
        conf.append(dict(node=c.node, confirmed_day=c.meta.cycle, basis=c.basis, true_onset=onset,
                         **(classify(c.node, onset) if onset is not None else dict(cls="no_true_event", lead_days=None))))
    allon = []
    for e in ev:
        if first <= e["start"] <= last:
            allon.append(dict(node=e["node"], type=e["type"], true_onset=e["start"], **classify(e["node"], e["start"])))
    n_w = sum(len(v) for v in warn.values())
    followed = sum(1 for n, cs in warn.items() for c in cs if any(e["node"] == n and c < e["start"] <= c + EW_WINDOW for e in ev))
    during = sum(1 for n, cs in warn.items() for c in cs if any(e["node"] == n and e["start"] <= c and (e["end"] is None or c < e["end"]) for e in ev))
    return dict(confirmed=conf, all_onsets=allon, n_warnings=n_w, warnings_followed_by_onset_60d=followed,
                warnings_while_node_disrupted=during)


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
        reps = ctx.of_kind("RiskReport")
        ew = early_warning_eval(ctx, world.sc, twin, ctx.t0_hook, res["trace"][-1]["t"])
        for x in ew["confirmed"] + ew["all_onsets"]:
            x.update(case=f"test-{i:05d}/t0={t0}")
        rec_entries = [e for e in r.ctx.gateway.log if e["kind"] == "recovery"]
        first_c = min((c.meta.cycle for c in conf), default=None)
        plans = ctx.of_kind("RecoveryPlanProposal")
        pve = []
        for p in plans:
            if any(e["plan_hash"] == p.plan_hash for e in rec_entries):
                d = p.decision_day
                pve.append((p.planned_unmet_next, float(out["product"]["unmet"][:, d:d + 28].sum())))
        prov_ok = sum(1 for m in ctx.messages.values() if m.meta.available_at <= m.meta.cycle and m.meta.producer and (m.meta.evidence or m.kind in ("CoordinatorDecision",)))
        reps_llm = sum(x.narrative_source != "template" for x in reps)
        row.update(cycles=len(res["trace"]), specialist_findings=sum(1 for f in F if f.round == 1), followup_findings=sum(1 for f in F if f.round == 2),
                   specialist_failures=sum(1 for f in F if f.status != "ok"), parallel_overlap_share=float(np.mean(overlap)) if overlap else None,
                   latency_a=float(np.mean([x["latency_a"] for x in res["trace"]])), latency_b=float(np.mean([x["latency_b"] for x in res["trace"]])),
                   reports=len(reps), report_levels=pd.Series([x.risk_level for x in reps]).value_counts().to_dict(),
                   contradictions=sum(len(x.contradictions) for x in reps), reports_llm=reps_llm,
                   ledger=res["ledger"], confirmations=len(conf), confirmation_basis=pd.Series([c.basis for c in conf]).value_counts().to_dict(),
                   early_warning=ew, probability_sources=sorted({v for e in ctx.of_kind("RiskEstimate") for v in e.source.values()}),
                   recovery_plans=len(plans), recovery_executed=len(rec_entries),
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
