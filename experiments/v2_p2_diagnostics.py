"""
Phase 2 diagnostics for PharmaNet-Disrupt v2 (run BEFORE any model training).

Measures the 10 items of the Phase 2 brief, the share of theoretically predictable onsets, and saves plots.
No model is trained. The only "scores" used are (a) the hidden true hazard (an oracle upper reference, analysis
only) and (b) a fixed, pre-specified, untrained composite of observable signals (sign-only, equal weights).

    python experiments/v2_p2_diagnostics.py      -> results/v2/phase2_diagnostics.json, figures/v2/*.png
"""
import glob
import json
import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.forecast.labels import HORIZONS, build_node_labels  # noqa: E402
from mapsc.sim2.asof import asof_series  # noqa: E402

ROOT = os.environ.get("V2_ROOT", "data_v2"); T = 730
OUT = os.environ.get("V2_OUT", "results/v2"); FIG = os.environ.get("V2_FIG", "figures/v2")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
SPLITS = ["val", "test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]
# sign: +1 = higher value means worse health (pre-specified from domain meaning, not fitted)
SIGNALS = {"batch_reject_rate": 1, "deviations": 1, "open_investigations": 1, "release_delay_days": 1,
           "credit_risk_score": 1, "payment_terms_stress_days": 1, "lead_time_dev_days": 1, "fulfil_cv": 1,
           "responsiveness_days": 1, "otif_rate": -1, "utilisation": 1}
FAMILY = {"batch_reject_rate": "quality", "deviations": "quality", "open_investigations": "quality",
          "release_delay_days": "quality", "credit_risk_score": "financial", "payment_terms_stress_days": "financial",
          "lead_time_dev_days": "operational", "fulfil_cv": "operational", "responsiveness_days": "operational",
          "otif_rate": "operational", "utilisation": "operational"}
LEAD_CATS = {"inspection_findings", "warning_letter", "corrective_action", "quality_deviation", "financial_distress",
             "discontinuation_notice"}
rep = {}


def load(split, t):
    if os.path.isdir(f"{ROOT}/{split}/{t}"):
        return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/{split}/{t}/*.parquet"))], ignore_index=True)
    return pd.read_parquet(f"{ROOT}/{split}/{t}.parquet")


# ------------------------------------------------------------------ population standardisation constants (TRAIN only)
trs = load("train", "signals")
POP = trs.groupby("signal").value.agg(["mean", "std"]).to_dict("index")
del trs


def daily_signals(split, nodes):
    """(G,T) as-of daily z-series per signal for every supply node (observation_time <= t), population-standardised."""
    s = load(split, "signals")
    key = {(a, b): g for g, (a, b) in enumerate(zip(nodes.scenario_id, nodes.node_id))}
    Z = {k: np.full((len(nodes), T), np.nan, np.float32) for k in SIGNALS}
    for (sid, ent, sig), g in s[s.signal.isin(SIGNALS)].groupby(["scenario_id", "entity", "signal"]):
        i = key.get((sid, ent))
        if i is None:
            continue
        v, _ = asof_series(g, T)
        Z[sig][i] = SIGNALS[sig] * (v - POP[sig]["mean"]) / POP[sig]["std"]
    return Z, s


def alert_evidence(split, nodes):
    """(G,T) counts of LEADING alerts about the node observed in (t-90, t] (duplicates removed) and
    the max open external forecast probability for its region / corridor (event_time >= t, not cancelled)."""
    a = load(split, "alerts_v2"); nv2 = load(split, "nodes_v2")
    corr = dict(zip(zip(nv2.scenario_id, nv2.node_id), nv2.corridor))
    key = {(x, y): g for g, (x, y) in enumerate(zip(nodes.scenario_id, nodes.node_id))}
    cnt = np.zeros((len(nodes), T + 91), np.float32)
    lead = a[a.reported_category.isin(LEAD_CATS) & a.duplicate_of.isna() & (a.entity_type == "supplier")]
    for r in lead.itertuples():
        i = key.get((r.scenario_id, r.entity))
        if i is not None and r.observation_time < T:
            cnt[i, max(r.observation_time, 0)] += 1
    c = np.cumsum(cnt, 1); n90 = c[:, :T] - np.concatenate([np.zeros((len(nodes), 90)), c[:, :T - 90]], 1)
    fc = np.zeros((len(nodes), T), np.float32)
    ext = a[a.reported_category.isin(["storm_forecast", "port_congestion_forecast"])]
    byent = {}
    for (sid, ent), g in ext.groupby(["scenario_id", "entity"]):
        byent[(sid, ent)] = g
    for g, (sid, nid, reg) in enumerate(zip(nodes.scenario_id, nodes.node_id, nodes.region)):
        for ent in (reg, corr.get((sid, nid))):
            e = byent.get((sid, ent))
            if e is None:
                continue
            for _, f in e.groupby("event_time"):
                f = f.sort_values("observation_time")
                for k in range(len(f)):
                    r = f.iloc[k]
                    end = f.iloc[k + 1].observation_time if k + 1 < len(f) else T
                    lo, hi = max(int(r.observation_time), 0), min(int(min(end, r.event_time + 1)), T)
                    if hi > lo and r.status != "cancelled":
                        fc[g, lo:hi] = np.maximum(fc[g, lo:hi], r.forecast_prob or 0)
    return n90, fc, a


def auc(y, s):
    m = (y >= 0) & np.isfinite(s)
    yy = y[m] == 1
    return (float(roc_auc_score(yy, s[m])), float(average_precision_score(yy, s[m]))) if yy.any() and (~yy).any() else (np.nan, np.nan)


summary = {}
for split in SPLITS:
    lab = build_node_labels(ROOT, split)
    nodes = lab["meta"]; on = lab["onsets"]
    Z, sig = daily_signals(split, nodes)
    n90, fc, al = alert_evidence(split, nodes)
    zs = np.stack([Z[k] for k in SIGNALS]); comp = np.nanmean(zs, 0)                  # untrained numeric composite
    comp = np.nan_to_num(comp, nan=0.0)
    evid = comp + 1.0 * np.minimum(n90, 3) + 3.0 * fc                                 # + alert evidence (fixed weights)
    hz = load(split, "node_health") if split in ("test", "test_ood_signal", "test_ood_severe") else None
    st = dict(nodes=len(nodes), onsets=len(on))
    st["onsets_by_type"] = on.event_type.value_counts().to_dict()
    for H in HORIZONS:
        y = lab["y"][H]
        st[f"H{H}"] = dict(base_rate=float((y == 1).sum() / (y >= 0).sum()))
        st[f"H{H}"]["auroc_auprc_numeric_composite"] = auc(y, comp)
        st[f"H{H}"]["auroc_auprc_composite_plus_alerts"] = auc(y, evid)
    if hz is not None:
        hz = hz.sort_values(["scenario_id", "node_id", "day"])
        key = dict(zip(zip(nodes.scenario_id, nodes.node_id), range(len(nodes))))
        Hz = np.zeros((len(nodes), T), np.float32)
        for (sid, nid), g in hz.groupby(["scenario_id", "node_id"], sort=False):
            Hz[key[(sid, nid)]] = g.true_hazard.to_numpy()
        for H in HORIZONS:          # oracle reference: integrated true hazard over (t, t+H] for hazard-driven types
            c = np.concatenate([np.zeros((len(nodes), 1)), np.cumsum(Hz, 1)], 1)
            idx = np.arange(T); hi = np.minimum(idx + H + 1, T)
            integ = c[:, hi] - c[:, idx + 1]
            st[f"H{H}"]["auroc_auprc_ORACLE_true_hazard_hidden"] = auc(lab["y"][H], integ)
        del hz
    # ---------------- 1,2: event-aligned trends vs controls ----------------
    rel = np.arange(-90, 31)
    if split == "test":
        rng = np.random.default_rng(0)
        curves = {}
        for name in list(SIGNALS) + ["composite", "lead_alerts_90d", "open_forecast_prob"]:
            arr = Z[name] if name in Z else (comp if name == "composite" else (n90 if name == "lead_alerts_90d" else fc))
            by = {}
            for o in on.itertuples():
                if 90 <= o.onset_day <= T - 31:
                    by.setdefault(o.event_type, []).append(arr[o.g, o.onset_day + rel])
            ctrl = []
            ok = lab["eligible"] & ((lab["days_to_onset"] < 0) | (lab["days_to_onset"] > 150))
            cand = np.argwhere(ok[:, 90:T - 31]); pick = cand[rng.choice(len(cand), min(3000, len(cand)), replace=False)]
            for g, d in pick:
                ctrl.append(arr[g, d + 90 + rel])
            agg = np.nanmean if name in ("deviations", "open_investigations", "batch_reject_rate", "lead_alerts_90d", "open_forecast_prob") else np.nanmedian
            curves[name] = {k: agg(np.array(v), 0) for k, v in by.items()}
            curves[name]["control (no onset within 150 d)"] = agg(np.array(ctrl), 0)
            curves[name]["_mean_all_onsets"] = np.nanmean(np.array(sum(by.values(), [])), 0)
        fig, axs = plt.subplots(3, 5, figsize=(22, 12))
        for ax, name in zip(axs.ravel(), list(curves)):
            for k, v in curves[name].items():
                if k == "_mean_all_onsets":
                    continue
                ax.plot(rel, v, lw=2.5 if k.startswith("control") else 1.4, color="black" if k.startswith("control") else None,
                        ls="--" if k.startswith("control") else "-", label=k)
            ax.axvline(0, color="grey", lw=0.8); ax.set_title(name); ax.set_xlabel("days relative to onset")
        axs.ravel()[0].legend(fontsize=7); fig.suptitle("v2 test: median (counts: mean) as-of z-signal (observation_time <= t) around disruption onset, by type, vs controls")
        fig.tight_layout(); fig.savefig(f"{FIG}/p2_signal_trends_by_type.png", dpi=110); plt.close(fig)
        rep["trend_pre_vs_control"] = {
            name: {k: dict(pre_m60_m31=float(np.nanmean(v[30:60])), pre_m14_m1=float(np.nanmean(v[76:90])), post_p7_p30=float(np.nanmean(v[97:]))) for k, v in curves[name].items()}
            for name in ["composite", "batch_reject_rate", "credit_risk_score", "lead_time_dev_days", "lead_alerts_90d", "open_forecast_prob"]}
        # ---------------- 3: false-positive warnings ----------------
        a = al[al.duplicate_of.isna() & al.reported_category.isin(LEAD_CATS - {"discontinuation_notice"}) & (al.entity_type == "supplier")]
        onset_by = on.groupby(["scenario_id", "node_id"]).onset_day.apply(list).to_dict()
        fp = {}
        for cat, g in a.groupby("reported_category"):
            hits = [any(0 < d - r.observation_time <= 120 for d in onset_by.get((r.scenario_id, r.entity), [])) for r in g.itertuples() if 0 <= r.observation_time < T - 120]
            fp[cat] = dict(n=len(hits), followed_by_onset_within_120d=float(np.mean(hits)) if hits else None)
        ext = al[al.reported_category.isin(["storm_forecast", "port_congestion_forecast"]) & (al.status == "forecast")]
        for cat, g in ext.groupby("reported_category"):
            fp[cat] = dict(n=len(g), materialised=float(g.true_event_id.notna().mean()))
        rum = al[al.source == "unverified report"]
        fp["unverified_report"] = dict(n=len(rum), true_false_alarm_share=float(rum.true_is_false_alarm.mean()))
        rep["false_positive_warnings_test"] = fp
        # ---------------- 5: publication / ingestion delays ----------------
        al2 = al[al.duplicate_of.isna()]
        dl = al2.assign(pub_delay=al2.publication_time - al2.event_time, ing_delay=al2.ingestion_time - al2.publication_time,
                        act_delay=al2.observation_time - al2.publication_time)
        rep["alert_delays_test"] = dl.groupby("source")[["pub_delay", "ing_delay", "act_delay"]].median().to_dict("index")
        sd = sig.assign(pub_delay=sig.publication_time - sig.event_time, obs_delay=sig.observation_time - sig.publication_time)
        rep["signal_delays_test"] = sd.groupby("family")[["pub_delay", "obs_delay"]].agg(["median", "max"]).round(1).to_dict()
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        for src, g in dl.groupby("source"):
            ax[0].hist(np.clip(g.pub_delay, -200, 200), bins=60, histtype="step", label=src)
        ax[0].set_title("alert publication_time - event_time (negative = published before the event / forecast)"); ax[0].legend(fontsize=6)
        ax[1].hist(np.clip(dl.ing_delay, 0, 45), bins=45); ax[1].set_title("ingestion_time - publication_time (days)")
        fig.tight_layout(); fig.savefig(f"{FIG}/p2_delays.png", dpi=110); plt.close(fig)
        # ---------------- 8: cross-supplier propagation ----------------
        dep = load(split, "dependencies"); nv2 = load(split, "nodes_v2")
        par = dict(zip(zip(nv2.scenario_id, nv2.node_id), nv2.parent_id)); reg = dict(zip(zip(nv2.scenario_id, nv2.node_id), nv2.region))
        api = dep[dep.relation == "supplies_api"]; apiset = set(zip(api.scenario_id, api.src, api.dst))
        pairs = {"same_region": [0, 0], "same_parent": [0, 0], "api_to_customer": [0, 0], "unrelated": [0, 0]}
        for sid, g in on.groupby("scenario_id"):
            ns = nv2[nv2.scenario_id == sid].node_id.tolist()
            od = g.groupby("node_id").onset_day.apply(list).to_dict()
            for x, yv in combinations(ns, 2):
                rel_ = ("api_to_customer" if ((sid, x, yv) in apiset or (sid, yv, x) in apiset) else
                        "same_parent" if par[(sid, x)] == par[(sid, yv)] else "same_region" if reg[(sid, x)] == reg[(sid, yv)] else "unrelated")
                for d in od.get(x, []):
                    pairs[rel_][0] += 1; pairs[rel_][1] += any(abs(d2 - d) <= 30 for d2 in od.get(yv, []))
        rep["propagation_test"] = {k: dict(onsets=v[0], partner_onset_within_30d=v[1] / max(v[0], 1)) for k, v in pairs.items()}
        ev = load(split, "events"); ap = ev[(ev.event_type == "api_shortage") & ev.impact_start.notna()]
        rep["propagation_test"]["api_shortage_to_downstream_link_impact_days"] = dict(
            n=len(ap), median=float((ap.impact_start - ap.start_day).median()), p90=float((ap.impact_start - ap.start_day).quantile(0.9)))
        rep["pathways_test"] = ev[ev.category == "supply"].groupby(["event_type", "v2_pathway"]).size().to_dict()
        rep["pathways_test"] = {f"{a}|{b}": int(c) for (a, b), c in rep["pathways_test"].items()}
    # ---------------- 4,6, predictable share ----------------
    rows = []
    a = al[al.duplicate_of.isna()]
    a_node = a[a.reported_category.isin(LEAD_CATS) & (a.entity_type == "supplier")]
    obs_by_node = a_node.groupby(["scenario_id", "entity"]).observation_time.apply(np.array).to_dict()
    for o in on.itertuples():
        r = dict(type=o.event_type)
        for H in HORIZONS:
            tq = o.onset_day - H
            if tq < 0:
                r[f"alert_H{H}"] = r[f"forecast_H{H}"] = r[f"numeric_H{H}"] = np.nan
                continue
            ob = obs_by_node.get((o.scenario_id, o.node_id), np.array([]))
            r[f"alert_H{H}"] = bool(((ob <= tq) & (ob > tq - 120)).any())
            r[f"forecast_H{H}"] = bool(fc[o.g, max(tq - 7, 0):tq + 1].max() >= 0.3)
            r[f"numeric_H{H}"] = bool(np.nanmax(comp[o.g, max(tq - 30, 0):tq + 1]) >= 1.0)
        rows.append(r)
    P = pd.DataFrame(rows)
    pred = {}
    for H in HORIZONS:
        P[f"any_H{H}"] = P[[f"alert_H{H}", f"forecast_H{H}", f"numeric_H{H}"]].max(axis=1)
        pred[f"H{H}"] = dict(overall=float(P[f"any_H{H}"].mean()),
                             by_type=P.groupby("type")[f"any_H{H}"].mean().round(3).to_dict(),
                             by_channel={c: float(P[f"{c}_H{H}"].mean()) for c in ("alert", "forecast", "numeric")})
    st["theoretically_predictable_share"] = pred
    # control false-positive rate of the same rule (node-days with no onset within 60 d)
    y60 = lab["y"][60]
    rule = (comp >= 1.0) | (np.minimum(n90, 1) > 0) | (fc >= 0.3)
    st["same_rule_on_negative_node_days"] = float(rule[y60 == 0].mean())
    # ---------------- 9 missing ----------------
    exp_w = (nodes.tier == "manufacturer").sum() * ((T + 84) // 7)
    st["missing"] = dict(weekly_operational_rows_observed_share=float((sig.signal == "otif_rate").sum() / exp_w),
                         monthly_quality_rows_observed_share=float((sig.signal == "deviations").sum() / (len(nodes) * ((T + 57) // 30))),
                         alerts_with_ingestion_outage=float(((al.ingestion_time - al.publication_time) >= 10).mean()))
    ld = pd.read_parquet(sorted(glob.glob(f"{ROOT}/{split}/link_daily/*.parquet"))[0], columns=["data_gap"])
    st["missing"]["link_daily_gap_share"] = float(ld.data_gap.mean())
    summary[split] = st
    print(split, json.dumps({k: v for k, v in st.items() if k.startswith("H") or k in ("onsets",)}, default=float)[:600], flush=True)
    print("  predictable:", {H: round(pred[f"H{H}"]["overall"], 3) for H in HORIZONS}, "rule on negatives:", round(st["same_rule_on_negative_node_days"], 3), flush=True)

rep["per_split"] = summary
# ---------------- 10: IID vs OOD table + plot ----------------
tab = pd.DataFrame({sp: {"onsets/node": s["onsets"] / s["nodes"], "base_rate_H30": s["H30"]["base_rate"],
                         "AUROC_numeric_H30": s["H30"]["auroc_auprc_numeric_composite"][0],
                         "AUROC_numeric+alerts_H30": s["H30"]["auroc_auprc_composite_plus_alerts"][0],
                         "AUROC_oracle_H30": s["H30"].get("auroc_auprc_ORACLE_true_hazard_hidden", [np.nan])[0],
                         "predictable_H30": s["theoretically_predictable_share"]["H30"]["overall"],
                         "rule_on_negatives": s["same_rule_on_negative_node_days"],
                         "weekly_rows_observed": s["missing"]["weekly_operational_rows_observed_share"]} for sp, s in summary.items()}).T
rep["iid_vs_ood_table"] = tab.round(4).to_dict("index")
print(tab.round(3).to_string())
def _clean(o):
    if isinstance(o, dict):
        return {(k if isinstance(k, (str, int, float, bool)) or k is None else "|".join(map(str, k))): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


json.dump(_clean(rep), open(f"{OUT}/phase2_diagnostics.json", "w"), indent=1, default=float)
fig, ax = plt.subplots(figsize=(9, 4))
pt = pd.DataFrame({sp: s["theoretically_predictable_share"]["H30"]["by_type"] for sp, s in summary.items()})
pt.plot.bar(ax=ax); ax.set_ylabel("share of onsets with a leading indicator by onset-30 d"); ax.set_title("v2: warnable onsets at H=30, by type and split")
fig.tight_layout(); fig.savefig(f"{FIG}/p2_predictable_by_type.png", dpi=110); plt.close(fig)
