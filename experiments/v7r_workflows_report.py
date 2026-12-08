"""Summarise results/v7r/workflows/rows.json (+ Phase 7 baselines from results/v2/phase7/rows.json)."""
import json

import numpy as np
import pandas as pd

R = pd.DataFrame(json.load(open("results/v7r/workflows/rows.json")))
P7 = pd.DataFrame(json.load(open("results/v2/phase7/rows.json")))
P7 = P7[P7.config.isin(["B0_phase6_direct", "B2_dynamic"])].rename(columns=dict(crit_unmet="unmet_critical"))
cols = ["total", "shortage", "holding", "surge", "premium", "unmet_units", "unmet_critical"]
out = {}
print("errors:", R[R.get("error").notna()][["i", "t", "config", "error"]].to_dict("records") if "error" in R else [])
for c in ["M0_default", "R_none", "R_high_risk", "R_all"]:
    d = R[R.config == c]
    out[c] = {k: float(d[k].sum()) for k in cols if k in d}
    out[c]["cases"] = int(len(d))
for c, name in (("B0_phase6_direct", "P7_B0"), ("B2_dynamic", "P7_B2")):
    d = P7[P7.config == c]
    out[name] = dict(total=float(d.total.sum()), unmet_units=float(d.unmet.sum()) if "unmet" in d else None,
                     unmet_critical=float(d.unmet_critical.sum()), cases=int(len(d)))
base = out["M0_default"]["total"]
print(f"{'config':14s} {'cost (M)':>9s} {'vs M0':>7s} {'unmet':>10s} {'crit unmet':>11s}")
for k, v in out.items():
    print(f"{k:14s} {v['total'] / 1e6:9.2f} {100 * (v['total'] / base - 1):+6.1f}% {v.get('unmet_units') or float('nan'):10.0f} {v['unmet_critical']:11.0f}")
W = R[R.config.str.startswith("R_")]
agg = {}
for c, d in W.groupby("config"):
    led = pd.DataFrame(list(d.ledger))
    pve = [x for row in d.pve for x in row]
    pl = np.array([x[0] for x in pve]); ex = np.array([x[1] for x in pve])
    ew = [x for row in d.early_warning for x in row]
    leads = [x["lead_days"] for x in ew if x["lead_days"] is not None]
    agg[c] = dict(cycles=int(d.cycles.sum()), specialist_findings=int(d.specialist_findings.sum()), followup_findings=int(d.followup_findings.sum()),
                  specialist_failures=int(d.specialist_failures.sum()), parallel_overlap=float(d.parallel_overlap_share.mean()),
                  latency_a=float(d.latency_a.mean()), latency_b=float(d.latency_b.mean()), reports=int(d.reports.sum()),
                  contradictions=int(d.contradictions.sum()), **{f"ledger_{k}": int(led[k].sum()) for k in led.columns},
                  confirmations=int(d.confirmations.sum()), recovery_plans=int(d.recovery_plans.sum()), recovery_executed=int(d.recovery_executed.sum()),
                  compliance_rejections=int(d.compliance_rejections.sum()), safety_rejections=int(d.safety_rejections.sum()),
                  recovery_before_confirmation=int(d.recovery_before_confirmation.sum()), preparedness_entries=int(d.preparedness_entries.sum()),
                  planned_unmet_4w=float(pl.sum()), executed_unmet_4w=float(ex.sum()),
                  wape_4w=float(np.abs(pl - ex).sum() / max(ex.sum(), 1)), corr_4w=float(np.corrcoef(pl, ex)[0, 1]) if len(pl) > 2 and pl.std() > 0 else None,
                  confirmed_nodes=len(ew), warned_before_confirmation=len(leads), median_lead_days=float(np.median(leads)) if leads else None,
                  provenance=float(d.provenance.mean()), wall=float(d.wall.mean()), errors=sum(len(e) for e in d.errors))
print(json.dumps(agg, indent=1))
json.dump(dict(outcomes=out, workflow=agg), open("results/v7r/workflows/summary.json", "w"), indent=1)
