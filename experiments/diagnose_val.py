"""Validation diagnostics (implementation.md §9). val (and train for fitting) only.

    python experiments/diagnose_val.py                 # run any missing experiment, then write the report
    python experiments/diagnose_val.py --report-only   # rebuild CSV and report from saved results

Writes results/benchmark/val_comparison.csv and val_diagnosis_report.md. A missing experiment is reported as
"Not completed"; no number is filled in for it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.benchmarks import selection as SEL  # noqa: E402
from mapsc.benchmarks import stats as S  # noqa: E402

EXP = os.path.dirname(os.path.abspath(__file__))
STAGES = [("hao_fidelity.json", ["bench_hao_fidelity.py"]),
          ("synthetic_validation.json", ["validate_synthetic.py"]),
          ("forecasting.json", ["bench_forecasting.py --stage sklearn", "bench_forecasting.py --stage gru",
                                "bench_forecasting.py --stage report"]),
          ("detection.json", ["bench_evidence.py --start 0 --n 20 --workers 3",
                              "bench_evidence.py --start 200 --n 60 --workers 3", "bench_detection.py"]),
          ("evidence_quality.json", ["bench_evidence_quality.py"]),
          ("recovery_gap_rows.json", ["bench_recovery.py --stage gap"]),
          ("recovery_ss_tuning.json", ["bench_recovery.py --stage tune"]),
          ("recovery_closed_rows.csv", ["bench_recovery.py --stage closed"])]
ROWS, PRIMARY = [], {}


def path(f):
    return os.path.join(D.OUT, f)


def load(f):
    if not os.path.exists(path(f)):
        return None
    return pd.read_csv(path(f)) if f.endswith(".csv") else json.load(open(path(f)))


def row(experiment, method, metric, value, n=None, comparator="", diff=None, lo=None, hi=None, p=None, note=""):
    ROWS.append(dict(experiment=experiment, method=method, metric=metric, value=value, n=n, comparator=comparator,
                     paired_diff=diff, ci_low=lo, ci_high=hi, p=p, note=note))


def f3(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def table(head, rows):
    def line(r):
        return "| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |"
    return [line(head), "|" + "---|" * len(head)] + [line(r) for r in rows]


def mark(m):
    return m + " †" if m.startswith("beat_") else m


def fp(p):
    return "<0.001" if p is not None and p < 0.001 else f3(p)


# ------------------------------------------------------------------------------------------------ 1 forecasting
def forecasting():
    r = load("forecasting.json")
    if r is None:
        log = os.path.join(D.CACHE, "forecasting.log")
        lines = [x for x in open(log).read().splitlines() if " phase3: auprc " in x] if os.path.exists(log) else []
        L = ["**Not completed.** `forecasting.json` is missing: the final report stage was stopped when the machine ran low on",
             "memory. Models were trained and their val predictions are cached; AUROC, Brier, calibration, lead time and the",
             "paired intervals were not saved."]
        rows = []
        for x in lines:
            h = x.split()[1]
            for m, a, ll in re.findall(r"(\w+): auprc ([\d.]+) ll ([\d.]+)", x):
                rows.append([h, m, a, ll])
                row("forecasting", m, f"{h}_auprc", float(a), note="from the log of the interrupted run; no interval")
                row("forecasting", m, f"{h}_log_loss", float(ll), note="from the log of the interrupted run; no interval")
        if rows:
            L += ["", "Point values printed before the stop (H30 and H60 not reached), val, no uncertainty:", ""]
            L += table(["Horizon", "Model", "AUPRC", "Log loss"], rows)
        return L + [""], "Partially completed" if rows else "Not completed"
    L = [f"{r['split']}; {r['note']}. Intervals: {r['bootstrap']}. GRU hidden size {r['gru_selected']['hidden']}, mean of "
         f"{r['gru_selected']['seeds']} seeds. Differences are Phase 3 minus the other model (for log loss and Brier,",
         "negative favours Phase 3). Only H30 log loss and AUPRC are primary; the rest is exploratory.", ""]
    for H, h in r["horizons"].items():
        models = h["models"]
        L += [f"### H{H} (base rate {next(iter(models.values()))['base_rate']:.4f})", ""]
        rows, rows2, rows3 = [], [], []
        ci = lambda v, k, d: f"{v[k]:.{d}f} [{v['ci'][k][0]:.{d}f}, {v['ci'][k][1]:.{d}f}]"
        for m, v in models.items():
            lt = v["lead_time"]
            rows.append([m, ci(v, "auroc", 3), ci(v, "auprc", 3), ci(v, "log_loss", 4), ci(v, "brier", 5)])
            rows2.append([m, v.get("calibrator", "frozen"), f3(v["ece_q15"], 5), f3(v["ece_u10"], 5),
                          f3(v["cal_intercept"], 2), f3(v["cal_slope"], 2), f3(v["mean_p"], 4)])
            rows3.append([m, f3(v["warning_precision"]), f3(v["warning_recall"]), lt["onsets"], f3(lt["warned_any"]),
                          f3(lt["warned_ge7d"]), f3(lt["warned_ge30d"]), f3(lt["median_lead_if_warned"], 0)])
            for k in ("auroc", "auprc", "log_loss", "brier"):
                row("forecasting", m, f"H{H}_{k}", v[k], n=v["n"], lo=v["ci"][k][0], hi=v["ci"][k][1],
                    note="network-cluster bootstrap")
            for k in ("ece_q15", "ece_u10", "cal_intercept", "cal_slope", "mean_p", "warning_precision", "warning_recall"):
                row("forecasting", m, f"H{H}_{k}", v[k], n=v["n"])
            for k in ("warned_any", "warned_ge7d", "warned_ge14d", "warned_ge30d", "warned_ge60d", "median_lead_if_warned"):
                row("forecasting", m, f"H{H}_lead_{k}", lt[k], n=lt["onsets"])
        L += table(["Model", "AUROC", "AUPRC", "Log loss", "Brier"], rows) + [""]
        L += table(["Model", "Calibrator", "ECE (quantile)", "ECE (uniform)", "Cal. intercept", "Cal. slope", "Mean p"], rows2) + [""]
        L += ["Warnings at the top 5 % of node-days; lead time counts alarms in the 60 days before an onset.", ""]
        L += table(["Model", "Precision", "Recall", "Onsets", "Warned", "Warned >= 7 d", ">= 30 d", "Median lead (d)"], rows3) + [""]
        rows = []
        for k, v in h["paired"].items():
            for met, x in v.items():
                rows.append([k, met, f"{x['diff']:+.5f}", f"[{x['ci_low']:+.5f}, {x['ci_high']:+.5f}]", fp(x["p_boot"])])
                row("forecasting", "phase3", f"H{H}_{met}", None, n=x["clusters"], comparator=k.split(" - ")[1],
                    diff=x["diff"], lo=x["ci_low"], hi=x["ci_high"], p=x["p_boot"], note="network-cluster bootstrap")
                if H == "30" and met in ("log_loss", "auprc"):
                    PRIMARY[f"forecast {k} {met}"] = x["p_boot"]
        L += table(["Paired difference", "Metric", "Difference", "95 % CI", "p (bootstrap)"], rows) + [""]
    return L, "Completed" if "gru" in r["horizons"]["30"]["models"] else "Partially completed"


# ------------------------------------------------------------------------------------------------ 2-4 detection
ORDER = ["local_threshold", "beat_adapted", "beat_adapted|literal_overlap", "beat_adapted_receipts",
         "beat_oracle_inv", "beat_oracle_inv|literal_overlap", "M1", "M2", "M3"]


def detection():
    r = load("detection.json")
    if r is None:
        return ["**Not completed.** `detection.json` is missing."], "Not completed"
    L = [f"Selection: {r['selection_networks']}; report: {r['report_networks']}. Budget used for selection: "
         f"{r['budget_false_episodes_per_node_year']} false episode per node-year.", ""]
    names = [m for m in ORDER if m in r["methods"]]
    rows, rows2 = [], []
    for m in names:
        v = r["methods"][m]
        label = m + (" (privileged)" if v.get("privileged") else "") + (" †" if m.startswith("beat_") else "")
        rows.append([label, v["events"], f3(v["detection_rate"]), f3(v["pre_onset_warning_rate"]),
                     f3(v["post_onset_detection_rate"]), f3(v["delay_median"], 0),
                     f3(v["false_episodes_per_node_year"], 2), f3(v["alert_precision"])])
        rows2.append([label, f3(v["supplier_hit1"]), f3(v["supplier_hit3"]), f3(v["edge_precision"]),
                      f3(v["edge_recall"]), f3(v["edge_f1"]), f3(v["edge_exact"]), f3(v["localisation_coverage"])])
        for k in ("detection_rate", "pre_onset_warning_rate", "post_onset_detection_rate", "delay_median",
                  "false_episodes_per_node_year", "alert_precision", "supplier_hit1", "supplier_hit3", "edge_precision",
                  "edge_recall", "edge_f1", "edge_exact", "edge_partial", "localisation_coverage"):
            note = ["secondary reference: unreproduced adaptation"] if m.startswith("beat_") else []
            note += ["privileged information"] if v.get("privileged") else []
            row("detection", m, k, v[k], n=v["events"], note="; ".join(note))
    L += ["† **Secondary reference rows: an unreproduced adaptation of Hao et al.** The implementation is no better than chance",
          "on the paper-style 4-tier simulator (see the fidelity table below). They support no superiority claim.", ""]
    L += table(["Method", "Events", "Detected", "Pre-onset", "At/after onset", "Median delay (d)", "FA / node-year",
                "Alert precision"], rows) + [""]
    L += table(["Method", "Supplier hit@1", "hit@3", "Edge precision", "Edge recall", "Edge F1", "Exact", "Coverage"], rows2)
    # paired, per network
    ev = pd.read_csv(path("detection_events.csv"))
    per = {m: g.groupby("scenario_id")[["detected", "edge_f1"]].mean() for m, g in ev.groupby("method")}
    pairs = [("M1", "beat_adapted"), ("M3", "beat_adapted"), ("beat_adapted", "local_threshold"), ("M1", "local_threshold"),
             ("M3", "M1"), ("M2", "M1"), ("beat_oracle_inv", "beat_adapted")]
    rows = []
    for a, b in pairs:
        if a not in per or b not in per:
            continue
        both = per[a].join(per[b], lsuffix="_a", rsuffix="_b", how="inner")
        for met in ("detected", "edge_f1"):
            j = both[[met + "_a", met + "_b"]].dropna()
            bs, w = S.paired_bootstrap(j[met + "_a"], j[met + "_b"]), S.wilcoxon_test(j[met + "_a"], j[met + "_b"])
            rows.append([f"{mark(a)} - {mark(b)}", met, f"{bs['mean_diff']:+.3f}", f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}]",
                         fp(w["p"]) if w["p"] is not None else w["note"], bs["n"]])
            row("detection", a, met, None, n=bs["n"], comparator=b, diff=bs["mean_diff"], lo=bs["ci_low"],
                hi=bs["ci_high"], p=w["p"], note=w["note"] or "per-network paired; Wilcoxon")
            if (a, b) == ("M3", "M1"):                       # Hao comparisons are secondary (spec §18.7)
                PRIMARY[f"detection {a}-{b} {met}"] = w["p"]
    L += ["", "Paired per-network differences (networks with at least one eligible event):", ""]
    L += table(["Pair", "Metric", "Mean diff", "95 % CI", "Wilcoxon p", "Networks"], rows)
    # matched false-alarm comparison for the tunable MAPSC arms
    rows = []
    for m in names:
        if m.startswith("M"):
            continue
        fa = r["methods"][m]["false_episodes_per_node_year"]
        out = [mark(m), f3(fa, 2), f3(r["methods"][m]["detection_rate"])]
        for arm in ("M1", "M2", "M3"):
            c = sorted(r["curves"].get(arm, []))                    # (threshold, false episodes, detection)
            # below the peak, near-constant alerting merges into few long episodes: not a lower false-alarm level
            peak = max(range(len(c)), key=lambda i: c[i][1]) if c else 0
            ok = [d for _, f, d in c[peak:] if f <= fa]
            out.append(f3(max(ok)) if ok else "n/a")
            if ok:
                row("detection", arm, "detection_rate_at_matched_false_alarms", max(ok), comparator=m,
                    note=f"at most {fa:.2f} false episodes per node-year (report-set curve)")
        rows.append(out)
    L += ["", "Detection at matched false-alarm level (best MAPSC threshold not exceeding the other method's rate, using only",
          "thresholds above the point where false episodes peak, see Departures):", ""]
    L += table(["Method", "FA / node-year", "Its detection", "M1", "M2", "M3"], rows)
    L += ["", "Selected configurations: " + "; ".join(f"`{m}` {r['methods'][m]['config']}"
                                                   + ("" if r['methods'][m].get('selection_within_budget', True) else
                                                      " (no configuration met the false-alarm budget)") for m in names)]
    warn = [[mark(m), f3(v["detection_rate"]), f3(v["false_episodes_per_node_year"], 2)]
            for m in names if (v := r["methods"][m].get("warning_signal_view"))]
    if warn:
        L += ["", "Secondary view for Hao: count a node's own changepoint warning as implicating it:", ""]
        L += table(["Method", "Detected", "FA / node-year"], warn)
    return L, "Partially completed"


def fidelity():
    r = load("hao_fidelity.json")
    if r is None:
        return ["**Not completed.** `hao_fidelity.json` is missing."]
    rows = []
    for k in ("proposed", "proposed_literal_overlap", "baseline"):
        v = r[k]
        rows.append([k, f3(v["detection_rate"]), f3(v.get("chance_detection")), f3(v["delay_mean"], 1),
                     f3(v.get("precision")), f3(v.get("n_candidates"), 1), f3(v.get("n_edges"), 1)])
        for m in ("detection_rate", "delay_mean", "precision", "n_candidates"):
            if m in v:
                row("hao_fidelity", k, m, v[m], n=v["trials"], note="paper-style 4-tier simulator")
    p = r["paper"]
    rows += [["paper: proposed", p["proposed"]["detection_rate"], "-", p["proposed"]["delay_mean"], "-", "-", "-"],
             ["paper: baseline", p["baseline"]["detection_rate"], "-", p["baseline"]["delay_mean"], "-", "-", "-"]]
    L = [f"Selected on seeds {r['selection_seeds']}, reported on {r['report_seeds']}: `{r['selected']}`.",
         "\"Chance\" is the mean share of all edges that end up in the candidate set; detection near that level means",
         "the candidates are not informative.", ""]
    L += table(["Run", "Detection", "Chance", "Mean delay", "Precision", "Candidates", "Edges"], rows)
    old = load("hao_fidelity_superseded.json")
    if old is not None:
        L += ["", "Simulator corrected to the paper's §V.A rules after the first run (see Departures). Superseded first run, "
              f"for the record: proposed {old['proposed']['detection_rate']:.2f} (chance {old['proposed']['chance_detection']:.2f}), "
              f"baseline {old['baseline']['detection_rate']:.2f}.",
              "The baseline compares inventory strictly below its 5th percentile; in the corrected simulator a cut-off buyer's",
              "other inputs pile up, and a buyer with one input sits at zero, which is often already the percentile."]
    return L


# ------------------------------------------------------------------------------------------------ 3 gating
def gating():
    """Frozen MAPSC warning gates applied to the Phase 3 probabilities on val."""
    from mapsc.benchmarks.forecasting import Phase3Forecaster, cached_rows
    X = cached_rows("val")
    m = Phase3Forecaster()
    p = m.predict_proba(X)
    use = (X.y30 >= 0).to_numpy()
    y = X.y30.to_numpy()[use] == 1
    rows = []
    gates = {"high_risk 0.10 (frozen)": 0.10, "report_min_p30 0.066 (frozen)": 0.066,
             "Phase 3 H30 alert threshold (frozen)": float(m.fc.thresholds[30]),
             "top 5 % of node-days": float(np.quantile(p[30][use], 0.95))}
    for name, thr in gates.items():
        a = p[30][use] >= thr
        v = [float(a.mean()), float(y[a].mean()) if a.any() else float("nan"), float(a[y].mean())]
        rows.append([name, f3(thr), f3(v[0]), f3(v[1]), f3(v[2])])
        for k, x in zip(("alarm_rate", "precision", "recall"), v):
            row("gating", name, f"H30_{k}", x, n=int(use.sum()))
    return table(["Gate on F30", "Threshold", "Share of node-days", "Precision", "Recall"], rows) + [
        "", "These gates only select thresholds on the same probabilities, so they cannot change AUROC or AUPRC."]


def evidence():
    r = load("evidence_quality.json")
    if r is None:
        return ["**Not completed.** `evidence_quality.json` is missing."], "Not completed"
    t, m, c, g = (r[k] for k in ("traceability", "injected_missing", "injected_contradiction", "explanation_grounding"))
    rows = [["Alert evidence with resolvable id and correct observation time", t["alert_items_with_resolvable_id_and_correct_time"], t["alert_items"]],
            ["Signal evidence with correct observation time (defect D2)", t["signal_items_with_correct_observation_time"], t["signal_items"]],
            ["Signal evidence with a record-level id", t["signal_items_with_record_level_id"], t["signal_items"]],
            ["Injected missing signals flagged by the specialist", m["flagged_in_specialist_finding"], m["cases"]],
            ["... still present in the Coordinator summary", m["flagged_in_final_summary"], m["cases"]],
            ["Injected contradiction flagged by a specialist", c["flagged_in_specialist_finding"], c["cases"]],
            ["... still present in the Coordinator summary (defect D1)", c["flagged_in_final_summary"], c["cases"]],
            ["Report probabilities equal to model output", g["probabilities_equal_model"], g["reports"]],
            ["Template narratives passing the number guard", g["template_narrative_passes_guard"], g["reports"]],
            ["Report evidence ids resolving to messages", g["evidence_ids_resolve"], g["reports"]],
            ["Guard rejections explained by the range-parsing fault (D5)", g["guard_failures_from_range_upper_bound"],
             g["reports"] - g["template_narrative_passes_guard"]],
            ["Report probabilities lying inside the report's own interval", g["interval_contains_probability"], g["interval_values"]]]
    for name, k, n in rows:
        row("evidence_quality", "M3", name.strip(". "), k / n if n else None, n=n)
    det = load("detection.json")
    L = table(["Check", "Passed", "Of"], rows)
    if det:
        L += ["", "Evidence coverage of detected events (at least one item about a true node by alert time): "
              + ", ".join(f"{a} {f3(det['methods'][a]['evidence_coverage'])}" for a in ("M2", "M3") if a in det["methods"]) + "."]
        for a in ("M2", "M3"):
            if a in det["methods"]:
                row("evidence_quality", a, "evidence_coverage", det["methods"][a]["evidence_coverage"])
        w = det.get("evidence_weight_sensitivity", {})
        if w:
            L += ["", "Predictive effect of forcing evidence into the alert score (threshold re-selected on the selection set):", ""]
            rows = [[a, f3(det["methods"][a]["detection_rate"]), f3(det["methods"][a]["false_episodes_per_node_year"], 2),
                     f3(det["methods"][a]["edge_f1"])] for a in ("M1",) if a in det["methods"]]
            rows += [[k, f3(v["detection_rate"]), f3(v["false_episodes_per_node_year"], 2), f3(v["edge_f1"])] for k, v in w.items()]
            L += table(["Arm and evidence weight", "Detected", "FA / node-year", "Edge F1"], rows)
    return L, "Partially completed"


# ------------------------------------------------------------------------------------------------ 5 recovery policies
def closed():
    d = load("recovery_closed_rows.csv")
    if d is None:
        return ["**Not completed.** `recovery_closed_rows.csv` is missing."], "Not completed", None
    mets = ["unmet_critical", "unmet_total", "economic_cost", "shortage_penalty"]
    per = d.groupby(["policy", "i"])[mets].sum()                    # network = unit of resampling
    cases = d[["i", "t0"]].drop_duplicates().shape[0]
    n_act = int(d[d.policy == "recovery_lp"].executed.gt(0).sum())
    order = [p for p in ("default_buyer", "recovery_lp", "mapsc_prep_high_risk", "mapsc_prep_all", "sS_dual", "myopic_lp",
                         "perfect_info_reference") if p in set(d.policy)]
    g = d.groupby("policy")
    rows = [[p, f3(g.unmet_critical.mean()[p], 0), f3(g.unmet_total.mean()[p], 0), f3(g.economic_cost.mean()[p], 0),
             int(g.executed.sum()[p]), int(g.safety_rejected.sum()[p]), int(g.compliance_rejected.sum()[p]),
             int(g.violations.sum()[p]) if p == "sS_dual" else "not measured †", "n/a"] for p in order]
    for p in order:
        for k in mets + ["executed", "safety_rejected", "compliance_rejected"] + (["violations"] if p == "sS_dual" else []):
            row("recovery_closed", p, f"mean_{k}", float(g[k].mean()[p]), n=cases)
    L = [f"{cases} cases ({d.i.nunique()} networks x 2 start days), 26 weeks each. A recovery decision was executed in "
         f"{n_act} of the cases. Unmet units and cost are means per case; the count columns are totals over all cases. Cost "
         "excludes the shortage penalty.", ""]
    L += table(["Policy", "Critical unmet", "Total unmet", "Cost (purchase+surge+holding)", "Weeks executed",
                "Safety rejections", "Compliance rejections", "Rule violations", "Expired units"], rows)
    rows = []
    base = per.loc["default_buyer"]
    for p in order:
        if p == "default_buyer":
            continue
        a = per.loc[p].reindex(base.index)
        for k in ("unmet_critical", "unmet_total", "economic_cost"):
            bs, w = S.paired_bootstrap(a[k], base[k]), S.wilcoxon_test(a[k], base[k])
            rel = bs["mean_diff"] / base[k].mean() if base[k].mean() else float("nan")
            rows.append([p, k, f"{bs['mean_diff']:+.0f}", f"{bs['sd_diff']:.0f}", f"[{bs['ci_low']:+.0f}, {bs['ci_high']:+.0f}]",
                         f"{100 * rel:+.2f} %", fp(w["p"]) if w["p"] is not None else w["note"]])
            row("recovery_closed", p, k, None, n=bs["n"], comparator="default_buyer", diff=bs["mean_diff"],
                lo=bs["ci_low"], hi=bs["ci_high"], p=w["p"], note=w["note"] or "per-network paired; Wilcoxon")
            if p == "recovery_lp" and k == "unmet_critical":
                PRIMARY["recovery recovery_lp-default critical unmet"] = w["p"]
    L += ["", "† Rule violations are counted independently only for the (s,S) baseline, whose orders pass through our own filter.",
          "Plans of the LP-type policies pass the frozen compliance and safety gates, which reject violating plans; their",
          "executed orders were not re-checked, so no zero is claimed for them.", "",
          "Paired differences against the Default Buyer (per network):", ""]
    L += table(["Policy", "Metric", "Mean diff", "SD", "95 % CI", "Relative", "Wilcoxon p"], rows)
    fails = {}
    for s in d.safety_failures.dropna():
        for k, v in json.loads(s).items():
            fails[k] = fails.get(k, 0) + v
    return L, "Completed", dict(d=d, per=per, fails=fails, order=order)


def lexicographic(info):
    L = ["**No recovery adjustment is selected.** " + SEL.EPSILON_W_UNAVAILABLE]
    if info is None:
        return L
    d = info["d"]
    cands = [dict(name=p, violations=int(g.violations.sum()), expired=None, unmet_critical=g.unmet_critical.sum(),
                  unmet_total=g.unmet_total.sum(), cost=g.economic_cost.sum())
             for p, g in d.groupby("policy") if p not in ("perfect_info_reference", "default_buyer")]
    try:
        SEL.select(cands, baseline_w=None, eps=None)
        L += ["", "ERROR: the selector returned a choice without a tolerance."]
    except SEL.NoTolerance:
        L += ["", f"The selector was run on the {len(cands)} candidate policies and refused to select, as specified.",
              "Stage 1 would use hard-rule violations; they are measured only for sS_dual (" +
              str(next(c["violations"] for c in cands if c["name"] == "sS_dual")) + "), the others rely on the frozen gates."]
    return L


# ------------------------------------------------------------------------------------------------ 6 gap
def gap():
    r = load("recovery_gap_rows.json")
    if r is None:
        return ["**Not completed.** `recovery_gap_rows.json` is missing."], "Not completed"
    cases = [x for x in r if x.get("case")]
    variants = [v for v in ("realistic", "true_demand", "true_loss", "true_duration", "true_events", "true_all")
                if all(f"{v}_exec8" in x for x in cases)]
    rows, rows2 = [], []
    for v in variants:
        p = np.array([x[f"{v}_plan8"] for x in cases])
        e = np.array([x[f"{v}_exec8"] for x in cases])
        ratio = e.sum() / max(p.sum(), 1)
        nets = pd.DataFrame(dict(i=[x["i"] for x in cases], p=p, e=e)).groupby("i").sum()
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(nets), (2000, len(nets)))
        boot = nets.e.to_numpy()[idx].sum(1) / np.maximum(nets.p.to_numpy()[idx].sum(1), 1)
        pw = np.concatenate([x[f"{v}_plan_weekly"] for x in cases])
        ew = np.concatenate([x[f"{v}_exec_weekly"] for x in cases])
        wape = np.abs(p - e).sum() / max(e.sum(), 1)
        corr = float(np.corrcoef(p, e)[0, 1]) if p.std() > 0 and e.std() > 0 else float("nan")
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append([v, f3(p.sum(), 0), f3(e.sum(), 0), f"{ratio:.2f}", f"[{lo:.2f}, {hi:.2f}]", f"{wape:.2f}", f3(corr, 2),
                     f3(float(np.corrcoef(pw, ew)[0, 1]) if pw.std() > 0 else float("nan"), 2)])
        row("recovery_gap", v, "executed_over_planned_unmet_8w", float(ratio), n=len(cases), lo=float(lo), hi=float(hi),
            note="sum executed unmet / sum planned unmet, 8 weeks")
        row("recovery_gap", v, "wape_8w", float(wape), n=len(cases))
        tot = lambda k: sum(x[f"{v}_{k}"] for x in cases)
        rows2.append([v, f"{tot('exec_orders8') / max(tot('plan_orders8'), 1):.3f}",
                      f"{tot('exec_receipts8') / max(tot('plan_ship8'), 1):.3f}",
                      f"{tot('exec8') / max(sum(x['none_exec8'] for x in cases), 1) - 1:+.2%}"])
    L = [f"{len(cases)} of {len(r)} cases had a confirmed disruption ({len({x['i'] for x in cases})} networks). One decision "
         "per case, 12-week plan, first 8 weeks evaluated. `true_*` variants replace one input with simulator truth "
         "(evaluation only).", "",
         "Ratio = total executed unmet units / total planned unmet units over the same 8 weeks.", ""]
    L += table(["Inputs", "Planned", "Executed", "Ratio", "95 % CI", "WAPE", "Corr. (case)", "Corr. (week)"], rows)
    L += ["", "Where plan and execution separate (totals over recovery-scope links, 8 weeks):", ""]
    L += table(["Inputs", "Executed / planned orders", "Receipts / planned shipments", "Executed unmet vs no decision"], rows2)
    L += ["", "Historical references (other cases, not targets): test networks 30-59, 1.41 realistic and 0.99 true-condition;",
          "val 0-29, 1.49 and 1.01."]
    return L, "Completed"


# ------------------------------------------------------------------------------------------------ 7, 8
def reactive(info):
    if info is None:
        return ["**Not completed.**"], "Not completed"
    per = info["per"]
    if "mapsc_prep_all" not in per.index.get_level_values(0):
        return ["**Not completed.**"], "Not completed"
    base = per.loc["recovery_lp"]
    rows = []
    for p in ("mapsc_prep_high_risk", "mapsc_prep_all"):
        a = per.loc[p].reindex(base.index)
        for k in ("unmet_critical", "unmet_total", "economic_cost"):
            bs, w = S.paired_bootstrap(a[k], base[k]), S.wilcoxon_test(a[k], base[k])
            rel = bs["mean_diff"] / base[k].mean() if base[k].mean() else float("nan")
            rows.append([p, k, f"{bs['mean_diff']:+.0f}", f"[{bs['ci_low']:+.0f}, {bs['ci_high']:+.0f}]", f"{100 * rel:+.2f} %",
                         fp(w["p"]) if w["p"] is not None else w["note"]])
            row("reactive_vs_mapsc", p, k, None, n=bs["n"], comparator="recovery_lp (reactive only)", diff=bs["mean_diff"],
                lo=bs["ci_low"], hi=bs["ci_high"], p=w["p"], note=w["note"])
            if k == "unmet_critical":                       # primary pairs, spec §18.7
                PRIMARY[f"recovery {p}-recovery_lp critical unmet"] = w["p"]
    d = info["d"]
    done = d[d.policy.str.startswith("mapsc_prep_")].groupby("policy").recommendations_completed.mean()
    L = ["Reactive-only = Workflow B alone. MAPSC = Workflows A and B with a **simulated** human accepting recommendations.",
         "Completed recommendations per case: " + ", ".join(f"{k} {v:.1f}" for k, v in done.items()) + ".",
         "Preparedness actions do not pass the compliance, safety or authorisation gates.", ""]
    L += table(["MAPSC variant", "Metric", "Mean diff vs reactive", "95 % CI", "Relative", "Wilcoxon p"], rows)
    net = per["unmet_critical"]
    spread = []
    for p in ("mapsc_prep_high_risk", "mapsc_prep_all"):
        x = (net.loc[p] - net.loc["recovery_lp"]).sort_values()
        spread.append(f"`{p}` better on {int((x < -1).sum())} networks, worse on {int((x > 1).sum())}, tied on "
                      f"{int((x.abs() <= 1).sum())}; three networks give {x.head(3).sum() / x.sum():.0%} of the net gain")
    L += ["", "Critical unmet units by network: " + "; ".join(spread) + ".",
          "The two arms do not spend the same: MAPSC costs about 5 % more. No non-predictive stocking rule with the same extra",
          "spend was run, so the reduction cannot be attributed to the predictions."]
    return L, "Completed"


def safety(info):
    L = ["Gate behaviour is covered by tests: `test_execution_requires_authorisation`, "
         "`test_heuristic_policies_cannot_bypass_hold_or_inactive_rules`, and the frozen "
         "`test_recovery_execution_cannot_bypass_safety`."]
    gate = load("recovery_gate_rows.csv")
    if info is None and gate is not None:
        return L + gate_section(gate), "Completed"
    if info is None:
        return L, "Partially completed"
    d = info["d"]
    lp = d[d.policy == "recovery_lp"]
    proposed = int(lp.executed.sum() + lp.safety_rejected.sum() + lp.compliance_rejected.sum())
    L += ["", f"In the closed loop the frozen Recovery LP reached the safety or compliance gate with {proposed} weekly plans: "
          f"{int(lp.executed.sum())} executed, {int(lp.safety_rejected.sum())} rejected by safety, "
          f"{int(lp.compliance_rejected.sum())} rejected by compliance.",
          "Failed safety checks (all LP-type policies): "
          + (", ".join(f"`{k}` {v}" for k, v in sorted(info["fails"].items(), key=lambda kv: -kv[1])) or "none") + "."]
    row("safety", "recovery_lp", "weekly_plans_rejected_by_safety", int(lp.safety_rejected.sum()), n=proposed)
    row("safety", "recovery_lp", "weekly_plans_rejected_by_compliance", int(lp.compliance_rejected.sum()), n=proposed)
    bad = lp[(lp.safety_rejected + lp.compliance_rejected) > 0]
    L += ["`capacity` compares each link's share times peak weekly demand with normal plus surge capacity.", "",
          "Cases with a rejected weekly plan (frozen Recovery LP):", ""]
    L += table(["Network", "Start day", "Executed", "Safety rejected", "Compliance rejected"],
               [[f"val-{int(r.i):05d}", int(r.t0), int(r.executed), int(r.safety_rejected), int(r.compliance_rejected)]
                for r in bad.sort_values(["i", "t0"]).itertuples()])
    return L, "Completed"


def gate_section(g):
    """Gate decisions of the frozen reactive workflow (Workflow B) over 26-week closed loops."""
    n_ex, n_s, n_c = (int(g[k].sum()) for k in ("executed", "safety_rejected", "compliance_rejected"))
    total = n_ex + n_s + n_c
    fails = {}
    for s in g.safety_failures.dropna():
        for k, v in json.loads(s).items():
            fails[k] = fails.get(k, 0) + v
    acted = g[(g.executed + g.safety_rejected + g.compliance_rejected) > 0]
    for k, v in (("executed", n_ex), ("safety_rejected", n_s), ("compliance_rejected", n_c),
                 ("solver_failed", int(g.solver_failed.sum())), ("violations", int(g.violations.sum()))):
        row("safety", "recovery_lp", f"weekly_plans_{k}", v, n=total, note=f"{len(g)} val networks, start day 180")
    L = ["", f"Closed loop of the frozen reactive workflow on {len(g)} val networks (30-{29 + len(g)}), start day 180, 26 weeks. "
         f"{len(acted)} networks reached the gates, with {total} weekly plans: {n_ex} executed, {n_s} rejected by safety, "
         f"{n_c} rejected by compliance. Solver failures {int(g.solver_failed.sum())}, rule violations in executed "
         f"decisions {int(g.violations.sum())}.",
         "Failed safety checks: " + (", ".join(f"`{k}` {v}" for k, v in fails.items()) or "none")
         + ". `capacity` compares each link's share times peak weekly demand with normal plus surge capacity.",
         "All compliance rejections come from one network (val-39), checked separately: rule R3, the plan put volume on an "
         "inactive or discontinued line in each of the 26 weeks, so nothing was executed there.",
         "These are counts of gate decisions, not evidence about recovery performance; one start day, few networks.", ""]
    L += table(["Network", "Executed", "Safety rejected", "Compliance rejected"],
               [[f"val-{int(r.i):05d}", int(r.executed), int(r.safety_rejected), int(r.compliance_rejected)]
                for r in acted.itertuples()])
    return L


def buffer_section():
    d, cal = load("recovery_buffer_rows.csv"), load("recovery_buffer_calibration.json")
    c = load("recovery_closed_rows.csv")
    if d is None or cal is None or c is None:
        return ["**Not completed.**"], "Not completed", []
    allr = pd.concat([c[c.policy.isin(["recovery_lp", "mapsc_prep_high_risk", "mapsc_prep_all"])], d], ignore_index=True)
    mets = ["unmet_critical", "unmet_total", "economic_cost", "shortage_penalty"]
    g = allr.groupby("policy")[mets].mean()
    per = allr.groupby(["policy", "i"])[mets].sum()
    kk = {n: v["k"] for n, v in cal["controls"].items()}
    order = ["recovery_lp", "buffer_critical", "buffer_uniform", "mapsc_prep_high_risk", "mapsc_prep_all"]
    rows = [[p, f"{kk[p]:.3f}" if p in kk else "-", f3(g.economic_cost[p], 0), f3(g.shortage_penalty[p], 0),
             f3(g.unmet_critical[p], 0), f3(g.unmet_total[p], 0)] for p in order]
    for p in order:
        for k in mets:
            row("spend_matched_control", p, f"mean_{k}", float(g[k][p]), n=60,
                note=f"buffer multiplier {kk[p]}" if p in kk else "")
    L = [f"Control definition and calibration rule: spec §18.8. Both controls are the frozen reactive workflow plus a constant",
         f"stock-multiplier floor, with no forecast or agent signal. Spend target {cal['target_spend']:,.0f} (mean cost of",
         f"`{cal['target_arm']}`, tolerance {cal['tolerance']:.1%}); calibrated on spend alone, then outcomes were read.", ""]
    L += table(["Policy", "Floor k", "Spend (purchase+surge+holding)", "Shortage penalty", "Critical unmet", "Total unmet"], rows)
    L += ["", "Spend gaps to target: " + ", ".join(f"{n} {v['relative_gap']:+.2%} ({'matched' if v['matched'] else 'NOT matched'})"
                                                  for n, v in cal["controls"].items()) + ".", ""]
    keys, out = [], []
    pairs = [("mapsc_prep_high_risk", "buffer_uniform", True), ("mapsc_prep_all", "buffer_uniform", True),
             ("mapsc_prep_high_risk", "buffer_critical", False), ("mapsc_prep_all", "buffer_critical", False),
             ("buffer_uniform", "recovery_lp", False), ("buffer_critical", "recovery_lp", False)]
    for a, b, primary in pairs:
        x, y = per.loc[a].reindex(per.loc[b].index), per.loc[b]
        for k in ("unmet_critical", "unmet_total", "economic_cost"):
            bs, w = S.paired_bootstrap(x[k], y[k]), S.wilcoxon_test(x[k], y[k])
            out.append([f"{a} - {b}", k, f"{bs['mean_diff']:+.0f}", f"[{bs['ci_low']:+.0f}, {bs['ci_high']:+.0f}]",
                        fp(w["p"]) if w["p"] is not None else w["note"]])
            row("spend_matched_control", a, k, None, n=bs["n"], comparator=b, diff=bs["mean_diff"], lo=bs["ci_low"],
                hi=bs["ci_high"], p=w["p"], note=("primary; " if primary and k == "unmet_critical" else "") + (w["note"] or "per-network paired; Wilcoxon"))
            if primary and k == "unmet_critical":
                PRIMARY[f"control {a}-{b} critical unmet"] = w["p"]
                keys.append(f"control {a}-{b} critical unmet")
    L += ["Paired differences per network (negative = MAPSC or the first policy has fewer units unmet / lower cost):", ""]
    L += table(["Pair", "Metric", "Mean diff", "95 % CI", "Wilcoxon p"], out)
    return L, "Completed", keys


def buffer_verdict(holm, keys):
    L = ["", "Reading rule (spec §18.8): MAPSC is called better than extra stock only if it has fewer critical unmet units than",
         "the spend-matched uniform buffer with Holm p < 0.05."]
    for k in keys:
        a = k.split()[1].split("-")[0]
        diff = next((r for r in ROWS if r["experiment"] == "spend_matched_control" and r["method"] == a
                     and r["comparator"] == "buffer_uniform" and r["metric"] == "unmet_critical"), None)
        if k not in holm:
            L.append(f"* `{a}`: no test (unsuitable); not distinguished from extra stock.")
        else:
            sign = "fewer" if diff["paired_diff"] < 0 else "more"
            verdict = ("better than extra stock" if holm[k] < 0.05 and diff["paired_diff"] < 0 else
                       "WORSE than extra stock" if holm[k] < 0.05 else "not distinguished from extra stock")
            L.append(f"* `{a}`: {sign} critical unmet units than the uniform buffer by {abs(diff['paired_diff']):.0f} per network "
                     f"(raw p {fp(PRIMARY[k])}, Holm p {fp(holm[k])}): **{verdict}**.")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(D.OUT, exist_ok=True)
    if not a.report_only:
        for out, cmds in STAGES:
            if os.path.exists(path(out)):
                continue
            for c in cmds:
                script, *args = c.split()
                subprocess.run([sys.executable, os.path.join(EXP, script), *args], check=True, cwd=D.ROOT)
    s1, st1 = forecasting()
    s2, st2 = detection()
    sfid = fidelity()
    s3 = gating()
    s4, st4 = evidence()
    s5, st5, info = closed()
    s5b = lexicographic(info)
    s6, st6 = gap()
    s7, st7 = reactive(info)
    s8, st8 = safety(info)
    s9, st9, keys = buffer_section()
    holm = S.holm(PRIMARY)
    s9 += buffer_verdict(holm, keys) if keys else []
    findings = os.path.join(D.OUT, "findings.md")
    L = ["# Validation diagnosis report", "",
         "Validation data only. **No test-split benchmark was run.** Thresholds and configurations were chosen on `val`,",
         "so nothing here is a held-out result. All data are synthetic. Spec: `docs/BENCHMARK_SPEC.md`.", ""]
    if os.path.exists(findings):
        L += [open(findings, encoding="utf-8").read().strip(), ""]
    L += ["## Status of the experiments", ""]
    L += table(["#", "Experiment", "Status", "Reason / scope"], [
        [1, "Phase 3 vs logistic, GBDT, GRU", st1, "val-selected, so optimistic"],
        [2, "Hao recurrence vs local threshold", st2, "adapted reproduction, secondary only (no better than chance on the paper-style simulator); 20 + 60 networks"],
        [3, "Warning gates vs raw Phase 3", "Completed", ""],
        [4, "Evidence / localisation quality", st4, "30 val networks, one day; wording quality not rated by humans"],
        [5, "Recovery policies and selection rule", st5, "all candidates evaluated; no policy selected (no epsilon_W)"],
        [6, "Planned vs executed gap", st6, ""],
        [7, "Reactive-only vs MAPSC", st7, "human acceptance of recommendations is simulated"],
        [8, "Safety and compliance", st8, "gate counts from the closed loop; behaviour covered by tests"],
        [9, "Spend-matched non-predictive buffer (added)", st9, "pre-registered after the closed-loop results; spec §18.8"]])
    L += ["", "## 1. Forecasting", ""] + s1
    L += ["## 2. Detection and localisation", ""] + s2 + ["", "### Hao implementation on the paper-style simulator", ""] + sfid
    L += ["", "## 3. Warning gates", ""] + s3
    L += ["", "## 4. Evidence quality versus predictive performance", ""] + s4
    L += ["", "## 5. Recovery policies", ""] + s5 + ["", "### Lexicographic selection", ""] + s5b
    L += ["", "## 6. Planned versus executed shortages", ""] + s6
    L += ["", "## 7. Reactive-only versus MAPSC", ""] + s7
    L += ["", "## 8. Safety and compliance", ""] + s8
    L += ["", "## 9. Spend-matched non-predictive buffer", ""] + s9
    L += ["", "## Multiplicity (primary comparisons, Holm)", ""]
    L += table(["Comparison", "Raw p", "Holm p"], [[k, fp(PRIMARY[k]), fp(v)] for k, v in sorted(holm.items(), key=lambda kv: kv[1])])
    L += ["", "Comparisons without a p-value (test unsuitable) are left out of the family. Everything not listed here is exploratory."]
    dev = os.path.join(D.OUT, "deviations.md")
    if os.path.exists(dev):
        L += ["", open(dev, encoding="utf-8").read().strip()]
    pd.DataFrame(ROWS).to_csv(path("val_comparison.csv"), index=False)
    open(path("val_diagnosis_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("rows", len(ROWS))


if __name__ == "__main__":
    main()
