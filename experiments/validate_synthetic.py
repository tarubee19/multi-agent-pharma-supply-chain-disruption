"""Synthetic-data validation (spec §12). train and val only.

    python experiments/validate_synthetic.py
Output: results/benchmark/synthetic_validation.json, synthetic_validation_report.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.forecast.labels import DISRUPTION_TYPES  # noqa: E402

T = 730


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    p = np.percentile(x, [25, 50, 75, 90])
    return dict(n=int(len(x)), mean=float(x.mean()), p25=float(p[0]), median=float(p[1]), p75=float(p[2]), p90=float(p[3]))


def analyse(split):
    path = lambda f: os.path.join(D.DATA, D.check_split(split), f"{f}.parquet")
    ev = pd.read_parquet(path("events"))
    prod = pd.read_parquet(path("products"))
    nodes = pd.read_parquet(path("nodes_v2"))
    links = pd.read_parquet(path("links"))
    short = pd.read_parquet(path("shortages"))
    out = dict(networks=int(nodes.scenario_id.nunique()), nodes=int(len(nodes)), products=int(len(prod)))
    sup = ev[ev.event_type.isin(DISRUPTION_TYPES) & (ev.start_day >= 0) & (ev.start_day < T)].copy()
    sup["censored_end"] = sup.end_day.isna() | (sup.end_day >= T)
    sup["duration"] = sup.end_day.fillna(T).clip(upper=T) - sup.start_day
    out["disruption_events"] = int(len(sup))
    out["events_per_network_year"] = float(len(sup) / out["networks"] / (T / 365))
    out["cause_mix"] = sup.event_type.value_counts(normalize=True).round(4).to_dict()
    out["confounder_events"] = ev[ev.event_type.isin(["planned_maintenance", "demand_surge"])].event_type.value_counts().to_dict()
    out["duration_days_uncensored"] = {c: q(g.duration[~g.censored_end]) for c, g in sup.groupby("event_type")}
    out["persistence"] = dict(share_not_resolved_by_day_730=float(sup.censored_end.mean()),
                              share_lasting_over_90_days=float((sup.duration > 90).mean()))
    out["severity"] = {c: q(g.severity) for c, g in sup.groupby("event_type")}
    gap = sup.recovery_day - sup.end_day
    out["recovery_tail_days"] = q(gap[gap >= 0])
    # criticality and categories
    out["product_share_critical"] = float(prod.critical.mean())
    cat_cols = [c for c in ("dosage_form", "therapeutic_class", "cold_chain") if c in prod.columns]
    out["products_by_category"] = {c: prod[c].value_counts(normalize=True).round(4).to_dict() for c in cat_cols}
    n_src = links.groupby(["scenario_id", "product_id"]).manufacturer.nunique()
    out["products_single_manufacturer_share"] = float((n_src == 1).mean())
    key = prod[["scenario_id", "product_id", "critical"] + cat_cols]
    s = short.merge(key, on=["scenario_id", "product_id"], how="left") if "product_id" in short.columns else short
    out["shortage_episodes"] = int(len(short))
    dur_col = next((c for c in ("duration_days", "duration") if c in s.columns), None)
    if dur_col is None and {"start_day", "end_day"} <= set(s.columns):
        s["duration_days"] = s.end_day.fillna(T) - s.start_day
        dur_col = "duration_days"
    if dur_col:
        out["shortage_duration_days"] = q(s[dur_col])
        out["shortage_duration_by_category"] = {
            c: {str(k): q(g[dur_col]) for k, g in s.groupby(c)} for c in cat_cols + ["critical"] if c in s.columns}
        out["shortage_episodes_per_product"] = float(len(s) / len(prod))
    # correlated outages: P(a second node of the same network starts within 14 days) vs a time-shuffled null
    hit = []
    for r in sup.itertuples():
        for n in json.loads(r.hit_nodes):
            hit.append((r.scenario_id, n, r.start_day, r.event_id))
    h = pd.DataFrame(hit, columns=["scenario_id", "node", "day", "event_id"])
    reg = dict(zip(zip(nodes.scenario_id, nodes.node_id), nodes.region))
    h["region"] = [reg.get((a, b)) for a, b in zip(h.scenario_id, h.node)]
    rng = np.random.default_rng(0)

    def co_rate(days):
        any_n = same_reg = 0
        for _, g in h.assign(day=days).groupby("scenario_id"):
            d, n, rg = g.day.to_numpy(), g.node.to_numpy(), g.region.to_numpy()
            near = (np.abs(d[:, None] - d[None, :]) <= 14) & (n[:, None] != n[None, :])
            any_n += int(near.any(1).sum())
            same_reg += int((near & (rg[:, None] == rg[None, :])).any(1).sum())
        return any_n / len(h), same_reg / len(h)

    obs = co_rate(h.day.to_numpy())
    null = np.mean([co_rate(rng.integers(0, T, len(h))) for _ in range(20)], 0)
    out["correlated_outages_within_14d"] = dict(observed_any_node=obs[0], uniform_time_null_any=float(null[0]),
                                                observed_same_region=obs[1], uniform_time_null_same_region=float(null[1]))
    multi = sup.hit_nodes.map(lambda x: len(json.loads(x)))
    out["events_hitting_multiple_nodes_share"] = float((multi > 1).mean())
    rep = h.groupby(["scenario_id", "node"]).size()
    out["recurrence_share_of_affected_nodes_with_2plus_events"] = float((rep >= 2).mean())
    out["network_size"] = dict(
        manufacturers_per_network=q(nodes[nodes.node_id.str.startswith("MFR")].groupby("scenario_id").size()),
        api_suppliers_per_network=q(nodes[nodes.node_id.str.startswith("API")].groupby("scenario_id").size()),
        links_per_network=q(links.groupby("scenario_id").size()))
    out["shelf_life_and_expiry"] = "not modelled by the simulator (no lot ages, expiry or disposal)"
    return out


# Public figures already cited in docs/DATASET.md §12 and used to calibrate the simulator.
REFERENCE = dict(
    fda_2019_task_force=dict(shortages=163, quality_or_manufacturing=0.63, demand=0.12, natural_disaster=0.05,
                             discontinuation=0.03, unknown=0.18),
    ashp_ama_2026=dict(new_shortages_sterile_injectable=0.58, single_manufacturer=0.48))


def report(res):
    t, v = res["train"], res["val"]
    mix = t["cause_mix"]
    qual = mix.get("quality_failure", 0) + mix.get("regulatory_action", 0)
    inj = {k: x for k, x in t["products_by_category"].get("dosage_form", {}).items() if "inject" in k.lower()}
    L = ["# Synthetic-data validation (train and val only)", "",
         "Generated by `experiments/validate_synthetic.py`. Numbers describe the simulator. They are not evidence that it",
         "matches real supply chains.", "", "## Main properties", "",
         "| Property | train | val |", "|---|---|---|"]
    rows = [("Networks", "networks"), ("Supply nodes", "nodes"), ("Disruption events", "disruption_events"),
            ("Events per network-year", "events_per_network_year"), ("Critical product share", "product_share_critical"),
            ("Single-manufacturer product share", "products_single_manufacturer_share"),
            ("Share of events hitting more than one node", "events_hitting_multiple_nodes_share"),
            ("Affected nodes with 2+ events", "recurrence_share_of_affected_nodes_with_2plus_events"),
            ("Buyer shortage episodes", "shortage_episodes")]
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    L += [f"| {n} | {fmt(t[k])} | {fmt(v[k])} |" for n, k in rows]
    L += ["", "## Cause mix and duration (train)", "", "| Event type | Share | Median days (resolved) | p90 | Median severity |",
          "|---|---|---|---|---|"]
    for c, s in sorted(mix.items(), key=lambda kv: -kv[1]):
        d, sv = t["duration_days_uncensored"].get(c), t["severity"].get(c)
        L.append(f"| {c} | {s:.3f} | {d['median'] if d else 'n/a'} | {d['p90'] if d else 'n/a'} | {fmt(sv['median']) if sv else 'n/a'} |")
    p, co = t["persistence"], t["correlated_outages_within_14d"]
    L += ["", f"Not resolved by day 730: {p['share_not_resolved_by_day_730']:.1%}; lasting over 90 days: {p['share_lasting_over_90_days']:.1%}.",
          "", "## Correlated outages", "",
          f"Share of node hits with another node of the same network hit within 14 days: {co['observed_any_node']:.3f} "
          f"(uniform-time null {co['uniform_time_null_any']:.3f}); same region: {co['observed_same_region']:.3f} "
          f"(null {co['uniform_time_null_same_region']:.3f})."]
    if t.get("shortage_duration_days"):
        d = t["shortage_duration_days"]
        L += ["", "## Buyer-level shortage episodes", "",
              f"Median duration {d['median']} days, p75 {d['p75']}, p90 {d['p90']} ({t['shortage_episodes_per_product']:.2f} per product over 730 days)."]
    cats = t.get("shortage_duration_by_category", {})
    if cats:
        L += ["", "## Medicine-category differences (train, buyer shortage episodes)", "",
              "| Grouping | Value | Episodes | Median days | p90 days |", "|---|---|---|---|---|"]
        for c, g in cats.items():
            L += [f"| {c} | {k} | {x['n']} | {x['median']:.0f} | {x['p90']:.0f} |" for k, x in g.items() if x]
    L += ["", "## Shelf life and expiry", "", t["shelf_life_and_expiry"].capitalize() + ". Nothing can be validated, and `W` and `epsilon_W` do not exist.",
          "", "## External reference points", "",
          "| Property | Public figure | Simulator (train) | Comparable? |", "|---|---|---|---|",
          f"| Quality / manufacturing share of causes | 0.63 (FDA Task Force 2019) | {qual:.2f} (quality + regulatory events) | Descriptive only: different unit and taxonomy |",
          f"| Natural disaster share | 0.05 | {mix.get('natural_disaster', 0):.2f} | Descriptive only |",
          f"| Discontinuation share | 0.03 | {mix.get('discontinuation', 0):.2f} | Descriptive only |",
          f"| Single-manufacturer share | 0.48 of new shortages (ASHP/AMA 2026) | {t['products_single_manufacturer_share']:.2f} of products | No: share of shortages vs share of products |",
          f"| Sterile injectable share | 0.58 of new shortages | {', '.join(f'{k} {x:.2f}' for k, x in inj.items()) or 'n/a'} of products | No: share of shortages vs share of products |",
          "| Shortage duration | market-level, often long | buyer-level stockout episodes | No |",
          "", "## What cannot be calibrated or validated", "",
          "* Public statistics describe market-level medicine shortages; simulator events are supplier-level disruptions.",
          "* These public figures were used to build the simulator (`docs/DATASET.md` §12), so any agreement is not independent evidence.",
          "* Unvalidated: warning-signal strength and noise, reporting delays, rumour rates, correlation between sites, recovery",
          "  dynamics, buyer ordering rule, costs and penalties.",
          "* No empirical or clinical validation is claimed.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    res = {s: analyse(s) for s in ("train", "val")}
    res["external_reference"] = REFERENCE
    os.makedirs(D.OUT, exist_ok=True)
    json.dump(res, open(os.path.join(D.OUT, "synthetic_validation.json"), "w"), indent=1, default=float)
    open(os.path.join(D.OUT, "synthetic_validation_report.md"), "w", encoding="utf-8").write(report(res))
    print("written")
