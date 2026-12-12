"""Final `test` report (spec §18.9): results/benchmark/test_report.md and test_comparison.csv.

Reuses the table builders of diagnose_val.py on the `test_*` result files. Nothing is selected here.

    BENCH_UNLOCK_TEST=final-2026-12-12 BENCH_SPLIT=test python experiments/diagnose_final.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(EXP), EXP]

from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.benchmarks import selection as SEL  # noqa: E402
from mapsc.benchmarks import stats as S  # noqa: E402
import diagnose_val as V  # noqa: E402

assert D.SPLIT == "test" and D.UNLOCK_TEST
TEST_FILES = {"forecasting.json", "detection.json", "detection_events.csv", "evidence_quality.json", "recovery_closed_rows.csv"}
V.path = lambda f: os.path.join(D.OUT, "test_" + f if f in TEST_FILES else f)
row, f3, fp, table, load = V.row, V.f3, V.fp, V.table, V.load
POLICIES = ["default_buyer", "recovery_lp", "mapsc_prep_all", "buffer_uniform", "buffer_uniform_matched", "buffer_critical",
            "sS_dual", "myopic_lp", "perfect_info_reference"]
LABEL = {"buffer_uniform": "buffer_uniform (val-fixed k)", "buffer_uniform_matched": "buffer_uniform_matched (post hoc)",
         "buffer_critical": "buffer_critical (diagnostic)"}
FAMILY = ("forecast ", "detection M3-M1 edge_f1", "control mapsc_prep_all-buffer_uniform critical unmet")   # §18.9


def gating():
    from mapsc.benchmarks.forecasting import Phase3Forecaster, cached_rows
    m = Phase3Forecaster()
    val, test = cached_rows("val"), cached_rows("test")
    pv, pt = m.predict_proba(val), m.predict_proba(test)
    uv, ut = (val.y30 >= 0).to_numpy(), (test.y30 >= 0).to_numpy()
    y = test.y30.to_numpy()[ut] == 1
    gates = {"high_risk 0.10 (frozen)": 0.10, "report_min_p30 0.066 (frozen)": 0.066,
             "Phase 3 H30 alert threshold (frozen)": float(m.fc.thresholds[30]),
             "top 5 % of val node-days (val threshold)": float(np.quantile(pv[30][uv], 0.95))}
    rows = []
    for name, thr in gates.items():
        a = pt[30][ut] >= thr
        v = [float(a.mean()), float(y[a].mean()) if a.any() else float("nan"), float(a[y].mean())]
        rows.append([name, f3(thr), f3(v[0]), f3(v[1]), f3(v[2])])
        for k, x in zip(("alarm_rate", "precision", "recall"), v):
            row("gating", name, f"H30_{k}", x, n=int(ut.sum()))
    return table(["Gate on F30", "Threshold", "Share of node-days", "Precision", "Recall"], rows) + [
        "", "Thresholds are the frozen gates or the val 95th percentile; none was re-selected on `test`. They only select",
        "thresholds on the same probabilities, so they cannot change AUROC or AUPRC."]


def closed():
    d = load("recovery_closed_rows.csv")
    cal = json.load(open(os.path.join(D.OUT, "test_recovery_buffer_calibration.json")))
    mets = ["unmet_critical", "unmet_total", "economic_cost", "shortage_penalty"]
    per = d.groupby(["policy", "i"])[mets].sum()
    g = d.groupby("policy")
    order = [p for p in POLICIES if p in set(d.policy)]
    cases = d[["i", "t0"]].drop_duplicates().shape[0]
    k = dict(buffer_uniform=cal["frozen_from_val"]["buffer_uniform"], buffer_critical=cal["frozen_from_val"]["buffer_critical"],
             buffer_uniform_matched=cal["matched"]["k"])
    rows = []
    for p in order:
        rows.append([LABEL.get(p, p), f"{k[p]:.3f}" if p in k else "-", f3(g.unmet_critical.mean()[p], 0), f3(g.unmet_total.mean()[p], 0),
                     f3(g.economic_cost.mean()[p], 0), f3(g.shortage_penalty.mean()[p], 0), int(g.executed.sum()[p]),
                     int(g.safety_rejected.sum()[p]), int(g.compliance_rejected.sum()[p]),
                     int(g.violations.sum()[p]) if p == "sS_dual" else "not measured †"])
        for m in mets + ["executed", "safety_rejected", "compliance_rejected"] + (["violations"] if p == "sS_dual" else []):
            row("recovery_closed", p, f"mean_{m}", float(g[m].mean()[p]), n=cases,
                note="post-hoc diagnostic" if p in ("buffer_uniform_matched", "buffer_critical") else "")
    L = [f"{cases} cases ({d.i.nunique()} networks x 2 start days), 26 weeks each, `test` 30-59. Means per case (counts are totals). "
         "Cost = purchase + surge + holding; the shortage penalty is shown separately.", ""]
    L += table(["Policy", "Floor k", "Critical unmet", "Total unmet", "Cost", "Shortage penalty", "Weeks executed", "Safety rej.",
                "Compliance rej.", "Rule violations"], rows)
    L += ["", f"Post-hoc matched floor: k = {cal['matched']['k']:.3f}, spend {cal['matched']['spend']:,.0f} vs target "
          f"{cal['target_spend']:,.0f} (`mapsc_prep_all`), gap {cal['matched']['relative_gap']:+.2%} "
          f"({'matched' if cal['matched']['matched'] else 'NOT matched'}); probes {[(p['k'], round(p['spend'])) for p in cal['matched']['probes']]}.",
          "", "† Rule violations are counted independently only for the (s,S) baseline (our own filter). The frozen reactive and "
          "MAPSC cycle never records them: **not measured**, no zero is claimed.", ""]
    keys, out = [], []
    pairs = [("mapsc_prep_all", "buffer_uniform", "PRIMARY"), ("mapsc_prep_all", "recovery_lp", "secondary baseline"),
             ("recovery_lp", "default_buyer", "secondary baseline"), ("buffer_uniform", "recovery_lp", "exploratory"),
             ("mapsc_prep_all", "buffer_uniform_matched", "post-hoc"), ("mapsc_prep_all", "buffer_critical", "post-hoc"),
             ("mapsc_prep_all", "default_buyer", "exploratory"), ("mapsc_prep_all", "sS_dual", "exploratory"),
             ("mapsc_prep_all", "myopic_lp", "exploratory"), ("mapsc_prep_all", "perfect_info_reference", "exploratory")]
    for a, b, tag in pairs:
        if a not in order or b not in order:
            continue
        x, y = per.loc[a].reindex(per.loc[b].index), per.loc[b]
        for m in ("unmet_critical", "unmet_total", "economic_cost"):
            bs, w = S.paired_bootstrap(x[m], y[m]), S.wilcoxon_test(x[m], y[m])
            out.append([f"{a} - {b}", tag, m, f"{bs['mean_diff']:+.0f}", f"[{bs['ci_low']:+.0f}, {bs['ci_high']:+.0f}]",
                        fp(w["p"]) if w["p"] is not None else w["note"]])
            row("recovery_closed", a, m, None, n=bs["n"], comparator=b, diff=bs["mean_diff"], lo=bs["ci_low"], hi=bs["ci_high"],
                p=w["p"], note=f"{tag}; " + (w["note"] or "per-network paired; Wilcoxon"))
            if tag == "PRIMARY" and m == "unmet_critical":
                V.PRIMARY["control mapsc_prep_all-buffer_uniform critical unmet"] = w["p"]
    L += ["Paired differences per network (negative = first policy has fewer units unmet / lower cost):", ""]
    L += table(["Pair", "Status", "Metric", "Mean diff", "95 % CI", "Wilcoxon p"], out)
    net = per["unmet_critical"]
    if "buffer_uniform" in order:
        x = (net.loc["mapsc_prep_all"] - net.loc["buffer_uniform"]).sort_values()
        L += ["", f"Critical unmet by network, MAPSC vs `buffer_uniform`: MAPSC lower on {int((x < -1).sum())} networks, higher on "
              f"{int((x > 1).sum())}, tied on {int((x.abs() <= 1).sum())}."]
    return L, d, per


def gates(d):
    lp = d[d.policy.isin(["recovery_lp", "mapsc_prep_all", "buffer_uniform", "buffer_critical", "buffer_uniform_matched",
                          "myopic_lp", "perfect_info_reference"])]
    rows = []
    for p, g in lp.groupby("policy"):
        n = int(g.executed.sum() + g.safety_rejected.sum() + g.compliance_rejected.sum())
        fails = {}
        for s in g.safety_failures.dropna():
            for k, v in json.loads(s).items():
                fails[k] = fails.get(k, 0) + v
        rows.append([p, n, int(g.executed.sum()), int(g.safety_rejected.sum()), int(g.compliance_rejected.sum()),
                     int(g.solver_failed.sum()), ", ".join(f"{k} {v}" for k, v in fails.items()) or "none"])
        for k, v in (("executed", g.executed.sum()), ("safety_rejected", g.safety_rejected.sum()),
                     ("compliance_rejected", g.compliance_rejected.sum())):
            row("safety", p, f"weekly_plans_{k}", int(v), n=n)
    L = ["Gate behaviour is covered by tests (`test_execution_requires_authorisation`, "
         "`test_heuristic_policies_cannot_bypass_hold_or_inactive_rules`, frozen `test_recovery_execution_cannot_bypass_safety`).",
         "Counts below are weekly plans that reached the frozen compliance / safety gates in the 26-week closed loops.", ""]
    L += table(["Policy", "Plans at the gates", "Executed", "Safety rejected", "Compliance rejected", "Solver failures",
                "Failed safety checks"], rows)
    ss = d[d.policy == "sS_dual"]
    L += ["", f"(s,S) orders audited by our own filter: {int(ss.violations.sum())} hard-rule violations. For the other policies "
          "violations are not measured."]
    return L


DEFECTS = [
    ["D1", "Follow-up round drops other specialists' findings for a node", "evidence-quality (contradiction/missing flags in the Coordinator summary); evidence-dependent arms M2/M3"],
    ["D2", "Signal evidence `observation_time` is event time, not observation time", "provenance-completeness (signal timestamps counted wrong); M2/M3 evidence"],
    ["D3", "Logistics port-congestion alerts appended after `_finish`", "logistics flags; M2/M3 evidence"],
    ["D4", "Narrative guard checks numbers only for membership", "narrative-grounding check"],
    ["D5", "Narrative guard misreads numeric ranges (`11.2%-12.2%`)", "template narrative guard pass rate"],
    ["D6", "Reported 'model interval' is a calibration-bin frequency band", "interval-containment check"]]


def main():
    s1, st1 = V.forecasting()
    s2, st2 = V.detection()
    sfid = V.fidelity()
    s3 = gating()
    s4, st4 = V.evidence()
    s5, d, per = closed()
    s5b = V.lexicographic(dict(d=d))
    s8 = gates(d)
    V.PRIMARY.update({k: v for k, v in V.PRIMARY.items() if k.startswith(FAMILY)})
    for k in [k for k in V.PRIMARY if not k.startswith(FAMILY)]:
        del V.PRIMARY[k]
    for k in [k for k in V.PRIMARY if k.startswith("detection") and not k.endswith("edge_f1")]:
        del V.PRIMARY[k]
    holm = S.holm(V.PRIMARY)
    head = "control mapsc_prep_all-buffer_uniform critical unmet"
    diff = next(r for r in V.ROWS if r["experiment"] == "recovery_closed" and r["method"] == "mapsc_prep_all"
                and r["comparator"] == "buffer_uniform" and r["metric"] == "unmet_critical")
    if head not in holm:
        verdict = "not distinguished from extra stock (no valid test)"
    elif holm[head] < 0.05 and diff["paired_diff"] < 0:
        verdict = "MAPSC reduces critical unmet demand MORE than the val-fixed non-predictive buffer"
    elif holm[head] < 0.05:
        verdict = "the val-fixed buffer is SIGNIFICANTLY BETTER than MAPSC on critical unmet demand"
    else:
        verdict = "MAPSC is NOT distinguished from extra stock on critical unmet demand"
    git = subprocess.run(["git", "diff", "--stat", "HEAD"], capture_output=True, text=True, cwd=D.ROOT).stdout.strip()
    tracked = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=D.ROOT).stdout.splitlines()
    modified = [x for x in tracked if not x.startswith("??")]
    L = ["# Final `test` report", "",
         "**`test` is a semi-held-out, post-development split** (it appeared in Phase 3-7R development reports; "
         "`docs/ARCHITECTURE_AUDIT.md` §5), not a fresh set. It was evaluated once, with every model, calibrator, threshold, "
         "configuration and buffer floor frozen from `val` (spec §18.9). All data are synthetic. `test_ood_*` stayed locked.", ""]
    L += ["## Headline (pre-registered, spec §18.9)", "",
          f"Closed loop, 26 weeks, critical unmet units per network: `mapsc_prep_all - buffer_uniform` (val-fixed floor) = "
          f"{diff['paired_diff']:+.0f} (95 % CI {diff['ci_low']:+.0f} to {diff['ci_high']:+.0f}), raw p {fp(V.PRIMARY.get(head))}, "
          f"Holm p {fp(holm.get(head))}: **{verdict}.** Reactive recovery is reported as a secondary baseline.", "",
          "Holm family on `test`: forecasting H30 log loss and AUPRC (Phase 3 vs logistic, LightGBM, GRU), detection M3 - M1 edge F1, "
          "and the closed-loop headline above. Everything else is exploratory.", ""]
    fnd = os.path.join(D.OUT, "test_findings.md")
    if os.path.exists(fnd):
        L += [open(fnd, encoding="utf-8").read().strip(), ""]
    L += ["## Status", ""]
    L += table(["#", "Experiment", "Status", "Scope"], [
        [1, "Forecasting H7-H60", st1, "frozen from val; all test networks"],
        [2, "Detection / localisation", st2, "test 200-259; Hao rows † are an unreproduced adaptation, excluded from claims"],
        [3, "Warning gates", "Completed", "frozen thresholds"],
        [4, "Evidence quality", st4, "test networks 200-229, one day; no human rating of wording"],
        [5, "Closed-loop recovery", "Completed", "test 30-59 x t0 {180, 450}; no policy selected (no epsilon_W)"],
        [8, "Safety and compliance gate counts", "Completed", "from the closed loops"]])
    L += ["", "## 1. Forecasting", ""] + s1
    L += ["## 2. Detection and localisation", ""] + s2 + ["", "### Hao implementation fidelity (synthetic check, run on val, not repeated)", ""] + sfid
    L += ["", "## 3. Warning gates", ""] + s3
    L += ["", "## 4. Evidence quality", ""] + s4
    L += ["", "## 5. Closed-loop recovery and the non-predictive buffer", ""] + s5 + ["", "### Lexicographic selection", ""] + s5b
    L += ["", "## 6. Safety and compliance gates", ""] + s8
    L += ["", "## Multiplicity (primary family, Holm)", ""]
    L += table(["Comparison", "Raw p", "Holm p"], [[k, fp(V.PRIMARY[k]), fp(v)] for k, v in sorted(holm.items(), key=lambda kv: kv[1])])
    L += ["", "Comparisons without a p-value (test unsuitable) are left out of the family.", "",
          "## Frozen Phase 7R defects and the metrics they touch", ""]
    L += table(["Defect", "What", "Metrics affected (annotation only; nothing repaired)"], DEFECTS)
    L += ["", "## Integrity checks", "",
          f"* Tracked files modified (`git status --porcelain`, lines not starting with `??`): {len(modified)}. "
          f"`git diff --stat HEAD`: {git or 'empty'}.",
          "* `test_ood_*` and `test` labels were used only by the scoring code of this evaluation; no threshold, model or floor was fitted on `test`."]
    dev = os.path.join(D.OUT, "test_deviations.md")
    if os.path.exists(dev):
        L += ["", open(dev, encoding="utf-8").read().strip()]
    L = [x.replace("threshold re-selected on the selection set", "thresholds frozen from val").replace("see Departures", "see the departures below") for x in L]
    pd.DataFrame(V.ROWS).to_csv(os.path.join(D.OUT, "test_comparison.csv"), index=False)
    open(os.path.join(D.OUT, "test_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("rows", len(V.ROWS), "modified", modified)


if __name__ == "__main__":
    main()
