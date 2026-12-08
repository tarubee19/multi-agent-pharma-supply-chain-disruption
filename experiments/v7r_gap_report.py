"""Summarise results/v7r/gap/{name}_rows.json (plan-vs-execution consistency and outcomes).
    python experiments/v7r_gap_report.py test          # or: val | test_fresh"""
import json, sys
import numpy as np
split = sys.argv[1] if len(sys.argv) > 1 else "test"
R = [r for r in json.load(open(f"results/v7r/gap/{split}_rows.json")) if r.get("case")]
V = ["old_diag", "old_controlled", "new_diag", "new_observed", "new_controlled"]
print(f"{split}: {len(R)} cases with a confirmed disruption (of {len(json.load(open(f'results/v7r/gap/{split}_rows.json')))})")
out = {}
for v in V:
    p8 = np.array([r[f"{v}_plan8"] for r in R]); e8 = np.array([r[f"{v}_exec8"] for r in R]); p4 = np.array([r[f"{v}_plan4"] for r in R]); e4 = np.array([r[f"{v}_exec4"] for r in R])
    none8 = np.array([r["none_exec8"] for r in R]); c8 = np.array([r[f"{v}_cost8"] for r in R]); cn = np.array([r["none_cost8"] for r in R])
    dem = np.array([r["demand8"] for r in R])
    pw = np.concatenate([r[f"{v}_plan_weekly"] for r in R]); ew = np.concatenate([r[f"{v}_exec_weekly"] for r in R])
    nfail = sum(r.get(f"{v}_status", 0) != 0 for r in R)
    o = dict(solver_failures=nfail, planned8=p8.sum(), executed8=e8.sum(), ratio_exec_to_plan8=e8.sum() / max(p8.sum(), 1), wape8=np.abs(p8 - e8).sum() / max(e8.sum(), 1),
             wape4=np.abs(p4 - e4).sum() / max(e4.sum(), 1), corr_case8=float(np.corrcoef(p8, e8)[0, 1]) if p8.std() > 0 else float("nan"),
             corr_weekly=float(np.corrcoef(pw, ew)[0, 1]) if pw.std() > 0 else float("nan"),
             cases_within_25pct=int(((np.abs(p8 - e8) <= 0.25 * np.maximum(np.maximum(p8, e8), 1)) | (np.maximum(p8, e8) < 0.001 * dem)).sum()),
             exec_vs_none_unmet=e8.sum() / max(none8.sum(), 1) - 1, worse_than_none=int((e8 > none8 * 1.02 + 10).sum()), better_than_none=int((e8 < none8 * 0.98 - 10).sum()),
             cost_vs_none=c8.sum() / cn.sum() - 1)
    out[v] = o
    print(f"{v:16s} fail {nfail} plan8 {p8.sum():>10.0f} exec8 {e8.sum():>10.0f} exec/plan {o['ratio_exec_to_plan8']:6.2f} WAPE8 {o['wape8']:.2f} WAPE4 {o['wape4']:.2f} "
          f"corr(case) {o['corr_case8']:.2f} corr(week) {o['corr_weekly']:.2f} within25% {o['cases_within_25pct']}/{len(R)} | unmet vs none {100*o['exec_vs_none_unmet']:+.1f}% "
          f"worse/better {o['worse_than_none']}/{o['better_than_none']} cost vs none {100*o['cost_vs_none']:+.1f}%")
json.dump(out, open(f"results/v7r/gap/{split}_summary.json", "w"), indent=1, default=float)
