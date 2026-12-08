"""Summarise results/v7r/workflows/rows.json (+ Phase 7 baselines read from results/v2/phase7/rows.json).

    python experiments/v7r_workflows_report.py
writes results/v7r/workflows/summary.json and results/v7r/workflows/per_case.csv (26-week window_cost per case)."""
import json

import numpy as np
import pandas as pd

R = pd.DataFrame(json.load(open("results/v7r/workflows/rows.json")))
P7 = pd.DataFrame(json.load(open("results/v2/phase7/rows.json")))
P7 = P7[P7.config.isin(["B0_phase6_direct", "B2_dynamic"])].rename(columns=dict(crit_unmet="unmet_critical", unmet="unmet_units"))
assert "error" not in R or R["error"].isna().all(), R[R["error"].notna()][["i", "t", "config", "error"]]
CFG = ["M0_default", "R_none", "R_high_risk", "R_all"]
cols = ["total", "shortage", "holding", "surge", "premium", "unmet_units", "unmet_critical"]

# ---------------- per case (also the source of the per-case table in the report)
pc = []
for (i, t), g in R.groupby(["i", "t"]):
    row = dict(i=int(i), t=int(t))
    for c in CFG:
        x = g[g.config == c].iloc[0]
        row[f"cost_{c}"] = float(x.total); row[f"unmet_{c}"] = float(x.unmet_units)
    for c, name in (("B0_phase6_direct", "P7_B0"), ("B2_dynamic", "P7_B2")):
        x = P7[(P7.i == i) & (P7.t == t) & (P7.config == c)].iloc[0]
        row[f"cost_{name}"] = float(x.total); row[f"unmet_{name}"] = float(x.unmet_units)
    pc.append(row)
pc = pd.DataFrame(pc)
pc.to_csv("results/v7r/workflows/per_case.csv", index=False)

# ---------------- outcomes
out = {}
for c in CFG:
    d = R[R.config == c]
    out[c] = {k: float(d[k].sum()) for k in cols} | dict(cases=int(len(d)))
for c, name in (("B0_phase6_direct", "P7_B0"), ("B2_dynamic", "P7_B2")):
    d = P7[P7.config == c]
    out[name] = dict(total=float(d.total.sum()), unmet_units=float(d.unmet_units.sum()), unmet_critical=float(d.unmet_critical.sum()), cases=int(len(d)))
ex2 = pc[pc.i != 2]
out["excluding_network_2"] = {c: float(ex2[f"cost_{c}"].sum()) for c in CFG + ["P7_B0", "P7_B2"]}
base = out["M0_default"]["total"]; ub = out["M0_default"]["unmet_units"]
print(f"{'config':14s} {'cost (M)':>9s} {'vs M0':>7s} {'unmet':>10s} {'vs M0':>7s} {'crit unmet':>11s}")
for k in CFG + ["P7_B0", "P7_B2"]:
    v = out[k]
    print(f"{k:14s} {v['total'] / 1e6:9.2f} {100 * (v['total'] / base - 1):+6.1f}% {v['unmet_units']:10.0f} {100 * (v['unmet_units'] / ub - 1):+6.1f}% {v['unmet_critical']:11.0f}")
print("cost excluding network 2 (M):", {k: round(v / 1e6, 2) for k, v in out["excluding_network_2"].items()})

# ---------------- workflow metrics
W = R[R.config.str.startswith("R_")]
agg = {}
for c, d in W.groupby("config"):
    led = pd.DataFrame(list(d.ledger))
    pve = [x for row in d.pve for x in row]
    pl = np.array([x[0] for x in pve]); ex = np.array([x[1] for x in pve])
    conf = [x for e in d.early_warning for x in e["confirmed"]]
    allo = [x for e in d.early_warning for x in e["all_onsets"]]
    cnt = lambda L: pd.Series([x["cls"] for x in L]).value_counts().to_dict()
    leads = lambda L: [x["lead_days"] for x in L if x["cls"] == "warned"]
    nw = int(sum(e["n_warnings"] for e in d.early_warning))
    agg[c] = dict(cycles=int(d.cycles.sum()), specialist_findings=int(d.specialist_findings.sum()), followup_findings=int(d.followup_findings.sum()),
                  specialist_failures=int(d.specialist_failures.sum()), parallel_overlap=float(d.parallel_overlap_share.mean()),
                  latency_a=float(d.latency_a.mean()), latency_b=float(d.latency_b.mean()), reports=int(d.reports.sum()),
                  reports_llm=int(d.reports_llm.sum()), probability_sources=sorted({s for x in d.probability_sources for s in x}),
                  contradictions=int(d.contradictions.sum()), **{f"ledger_{k}": int(led[k].sum()) for k in led.columns},
                  confirmations=int(d.confirmations.sum()), recovery_plans=int(d.recovery_plans.sum()), recovery_executed=int(d.recovery_executed.sum()),
                  compliance_rejections=int(d.compliance_rejections.sum()), safety_rejections=int(d.safety_rejections.sum()),
                  recovery_before_confirmation=int(d.recovery_before_confirmation.sum()), preparedness_entries=int(d.preparedness_entries.sum()),
                  planned_unmet_4w=float(pl.sum()), executed_unmet_4w=float(ex.sum()),
                  wape_4w=float(np.abs(pl - ex).sum() / max(ex.sum(), 1)), corr_4w=float(np.corrcoef(pl, ex)[0, 1]) if len(pl) > 2 and pl.std() > 0 else None,
                  ew_confirmed=conf, ew_confirmed_classes=cnt(conf), ew_confirmed_leads=leads(conf),
                  ew_all_onsets_classes=cnt(allo), ew_all_onsets_leads=leads(allo), ew_n_warnings=nw,
                  ew_warnings_followed_by_onset_60d=int(sum(e["warnings_followed_by_onset_60d"] for e in d.early_warning)),
                  ew_warnings_while_node_disrupted=int(sum(e["warnings_while_node_disrupted"] for e in d.early_warning)),
                  provenance=float(d.provenance.mean()), wall=float(d.wall.mean()), errors=sum(len(e) for e in d.errors))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ew_confirmed"} for k, v in agg.items()}, indent=1, default=float))
print("confirmed-disruption early-warning detail (identical across human policies if listed once):")
for x in agg["R_none"]["ew_confirmed"]:
    print("  ", x)
json.dump(dict(outcomes=out, workflow=agg), open("results/v7r/workflows/summary.json", "w"), indent=1, default=float)
