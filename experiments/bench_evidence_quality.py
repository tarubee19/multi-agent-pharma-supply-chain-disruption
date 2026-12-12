"""Evidence quality of frozen Phase 7R on val (spec §8): traceability, injected missing / contradictory evidence, grounding.

    python experiments/bench_evidence_quality.py          # needs cache/benchmark/evidence traces
Output: results/benchmark/evidence_quality.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.agents_v2.config import V7RConfig  # noqa: E402
from mapsc.agents_v2.graph_v7r import V7RRunner  # noqa: E402
from mapsc.agents_v2.messages import RiskEstimate, RiskReport  # noqa: E402
from mapsc.agents_v2.recovery_exec import RecoveryPolicy  # noqa: E402
from mapsc.agents_v2.risk_assessment_agent import validate_narrative  # noqa: E402
from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.closedloop.diagnosis import DurationModel  # noqa: E402
from mapsc.closedloop.world import World  # noqa: E402
from mapsc.forecast.features import resolve  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import network_twin  # noqa: E402
from mapsc.prescribe import data as PD  # noqa: E402

N_INJECT = 30                       # val 200-229, decision day 366
DAY = 366


def traceability(tb):
    files = sorted(glob.glob(os.path.join(D.CACHE, "evidence", f"{D.SPLIT}-*.joblib")))
    alerts = tb["alerts_v2"].set_index(["scenario_id", "alert_id"]).observation_time
    counts = dict(alert=[0, 0], signal=[0, 0], other=0)
    for f in files:
        s = os.path.basename(f)[:-7]
        sig = tb["signals"][tb["signals"].scenario_id == s]
        series = {k: np.sort(g.observation_time.to_numpy()) for k, g in sig.groupby(["entity", "signal"])}
        et = {k: g.sort_values(["observation_time", "publication_time"], kind="stable") for k, g in sig.groupby(["entity", "signal"])}
        for c in joblib.load(f):
            for node, items in c["evidence"].items():
                for e in items:
                    if e.get("kind") == "alert":
                        counts["alert"][1] += 1
                        counts["alert"][0] += int((s, e["id"]) in alerts.index and int(alerts.loc[(s, e["id"])]) == e["observation_time"])
                    elif e.get("kind") == "signal" and (node, e.get("name")) in series:
                        o = series[(node, e["name"])]
                        k = np.searchsorted(o, c["t"], "right") - 1
                        counts["signal"][1] += 1
                        true_obs = int(et[(node, e["name"])].observation_time.iloc[k]) if k >= 0 else None
                        counts["signal"][0] += int(e.get("observation_time") == true_obs)
                    else:
                        counts["other"] += 1
    return dict(networks=len(files),
                alert_items=counts["alert"][1], alert_items_with_resolvable_id_and_correct_time=counts["alert"][0],
                signal_items=counts["signal"][1], signal_items_with_correct_observation_time=counts["signal"][0],
                signal_items_with_record_level_id=0, other_items_without_source_record=counts["other"])


def one_cycle(i, tb, fc, dur):
    world = World(D.SPLIT, i)
    run = V7RRunner(world, network_twin(D.SPLIT, i), tb, fc, dur, cfg=V7RConfig(), network_index=i)
    ctx = run.ctx
    ctx.t0 = ctx.t0_hook = DAY
    pol = RecoveryPolicy(ctx.twin, DAY, 4, [])
    out = world.run(pol)
    ctx.new_cycle(DAY, world.observe(out, DAY, pol.snap[DAY]))
    ctx.state_held = sorted(PD.regulatory_holds(ctx.tables, DAY))
    a = run.graph_a.invoke(dict(t=DAY, findings=[], path=[]), config={"recursion_limit": ctx.cfg.recursion_limit})
    findings = [ctx.get(x) for x in a["findings"]]
    return ctx, findings, ctx.get(a["summary"])


def main():
    tb_all = D.tables(D.SPLIT)
    fc = RiskForecaster.load(os.path.join(D.ROOT, "results/v2/models/selected"))
    dur = DurationModel(pd.read_parquet(os.path.join(D.DATA, "train/events.parquet")))
    out = dict(traceability=traceability(tb_all))
    miss = dict(cases=0, flagged_in_specialist_finding=0, flagged_in_final_summary=0, already_flagged_without_injection=0)
    con = dict(cases=0, flagged_in_specialist_finding=0, flagged_in_final_summary=0, followed_up=0)
    ground = dict(reports=0, probabilities_equal_model=0, template_narrative_passes_guard=0, evidence_ids_resolve=0,
                  guard_failures_from_range_upper_bound=0, interval_values=0, interval_contains_probability=0)
    rng = np.random.default_rng(0)
    for i in range(200, 200 + N_INJECT):
        s = D.sid(D.SPLIT, i)
        tb = D.subset(tb_all, [s])
        ctx, findings, summ = one_cycle(i, tb, fc, dur)
        # grounding on the untouched cycle
        msgs = [ctx.get(m) if isinstance(m, str) else m for m in ctx.cycle_msgs]
        est = next(m for m in msgs if isinstance(m, RiskEstimate))
        ids = {m.meta.msg_id for m in msgs}
        for r in (m for m in msgs if isinstance(m, RiskReport)):
            ground["reports"] += 1
            ground["probabilities_equal_model"] += int(all(abs(r.probs[h] - float(est.probs[r.node][h])) < 1e-12 for h in r.probs))
            # every field of the report the template can quote a number from
            facts = dict(node=r.node, probs={str(h): v for h, v in r.probs.items()},
                         interval={str(h): v for h, v in r.interval.items()}, drivers=r.drivers,
                         contradictions=r.contradictions, missing=r.missing, affected=r.affected)
            ok, why = validate_narrative(r.narrative, facts)
            ground["template_narrative_passes_guard"] += int(r.narrative_source == "template" and ok)
            if not ok:
                hi = f"{100 * r.interval[30][1]:.1f}%"          # the guard reads "a%-b%" and drops b's first digit
                ground["guard_failures_from_range_upper_bound"] += int(why == f"number {hi[1:]} not in facts")
                print("guard:", s, r.node, why, flush=True)
            for h, (lo, up) in r.interval.items():
                ground["interval_values"] += 1
                ground["interval_contains_probability"] += int(lo <= r.probs[h] <= up)
            ground["evidence_ids_resolve"] += int(all(e in ids for e in r.meta.evidence))
        mfr = sorted(n for n in summ.nodes if n.startswith("MFR"))
        node = mfr[int(rng.integers(len(mfr)))]
        # injected MISSING evidence: all operational signals of one manufacturer removed
        has = lambda fs: any(f.specialist == "operations" and f.nodes.get(node, {}).get("missing") for f in fs)
        miss["already_flagged_without_injection"] += int(has(findings))
        t2 = dict(tb)
        t2["signals"] = tb["signals"][~((tb["signals"].entity == node) & (tb["signals"].family == "operational"))]
        _, f2, s2 = one_cycle(i, t2, fc, dur)
        miss["cases"] += 1
        miss["flagged_in_specialist_finding"] += int(has(f2))
        miss["flagged_in_final_summary"] += int(any(x.startswith("operations") for x in s2.nodes[node]["missing"]))
        # injected CONTRADICTION: an unverified quality-deviation report with no official source
        a = tb["alerts_v2"]
        # "official" exactly as the specialist sees it: same node after entity resolution, within its 180-day lookback
        official = a[(a.reported_category == "quality_deviation") & (a.source != "unverified report")
                     & (a.entity_text.astype(str).map(lambda x: resolve(x)[0]) == node)
                     & (a.observation_time > DAY - 180) & (a.observation_time <= DAY)]
        if len(official) == 0:
            row = a.iloc[0].to_dict()
            row.update(scenario_id=s, alert_id=int(a.alert_id.max()) + 1, source="unverified report", family="event_report",
                       entity_type="supplier", entity=node, entity_text=node, reported_category="quality_deviation",
                       text=f"Unconfirmed: quality deviation at {node}", event_time=DAY - 2, publication_time=DAY - 2,
                       ingestion_time=DAY - 2, observation_time=DAY - 2, duplicate_of=np.nan, forecast_prob=np.nan)
            t3 = dict(tb)
            t3["alerts_v2"] = pd.concat([a, pd.DataFrame([row])], ignore_index=True)
            _, f3, s3 = one_cycle(i, t3, fc, dur)
            con["cases"] += 1
            tag = "unverified report of quality_deviation"
            con["flagged_in_specialist_finding"] += int(any(tag in c for f in f3 for c in f.nodes.get(node, {}).get("contradictions", [])))
            con["flagged_in_final_summary"] += int(any(tag in c for c in s3.nodes[node]["contradictions"]))
            con["followed_up"] += int(any(f.round > 1 and node in f.nodes for f in f3))
        print(s, miss, con, flush=True)
    out.update(injected_missing=miss, injected_contradiction=con, explanation_grounding=ground)
    json.dump(out, open(os.path.join(D.OUT, D.PFX + "evidence_quality.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
