"""
Phase 4 - event-level impact dataset.

One row per (Phase 1 node onset, weekly prediction day t in [onset-60, onset-1] where the node was in the risk set).
Predictors = Phase 3 as-of features at t (cache/v2p3). Targets = the onset's primary event (hidden truth; used ONLY
as supervised targets). Row weight = 1 / (number of prediction rows of that onset), so each onset counts once.

    rows, onsets, report = build_impact_table("data_v2", "train")
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .dataset import build_table, feature_columns
from .labels import DISRUPTION_TYPES, build_node_labels

APPLICABLE = {"manufacturer": ["quality_failure", "regulatory_action", "logistics_disruption", "natural_disaster", "discontinuation"],
              "api_supplier": ["api_shortage", "natural_disaster"]}
TYPES = list(DISRUPTION_TYPES)
SEV_BINS = [0.5, 0.75, 0.95]
SEV_CATS = ["mild", "moderate", "severe", "catastrophic"]
LOOKBACK = 60
TARGETS = ["event_type", "severity", "duration", "log_duration", "permanent", "severity_cat", "theta_down", "theta_up",
           "reject_rate", "leadtime_mult", "transit_loss", "n_hit_nodes", "shared_root", "n_same_day", "primary_event_id",
           "affected_links", "affected_products"]


def sev_cat(s):
    return np.array(SEV_CATS)[np.searchsorted(SEV_BINS, np.asarray(s, float), side="right")]


def onset_targets(root, split):
    """One row per Phase 1 onset with its primary-event parameters (hidden truth -> targets only)."""
    lab = build_node_labels(root, split)
    on = lab["onsets"].copy()
    ev = pd.read_parquet(os.path.join(root, split, "events.parquet"))
    ev = ev[ev.event_type.isin(TYPES)].copy()
    ev["hits"] = ev.hit_nodes.map(json.loads)
    ex = ev.explode("hits")
    m = on.merge(ex, left_on=["scenario_id", "node_id", "onset_day"], right_on=["scenario_id", "hits", "start_day"], how="left",
                 suffixes=("", "_ev"))
    assert m.event_id.notna().all(), "onset without a matching event (event-to-node alignment)"
    m["n_same_day"] = m.groupby(["scenario_id", "node_id", "onset_day"]).event_id.transform("size")
    m = m.sort_values(["scenario_id", "node_id", "onset_day", "severity"], ascending=[True, True, True, False])
    m = m.drop_duplicates(["scenario_id", "node_id", "onset_day"], keep="first")
    out = pd.DataFrame(dict(
        scenario_id=m.scenario_id, node_id=m.node_id, onset_day=m.onset_day.astype(int), split=split,
        event_type=m.event_type_ev if "event_type_ev" in m else m.event_type, primary_event_id=m.event_id.astype(int),
        severity=m.severity.astype(float), permanent=m.end_day.isna(),
        duration=(m.end_day - m.start_day).astype(float), theta_down=m.theta_down, theta_up=m.theta_up,
        reject_rate=m.reject_rate, leadtime_mult=m.leadtime_mult, transit_loss=m.transit_loss,
        n_hit_nodes=m.hit_nodes.map(lambda x: len(json.loads(x))),
        affected_links=m.affected_links, affected_products=m.affected_products, n_same_day=m.n_same_day.astype(int)))
    out["shared_root"] = out.n_hit_nodes > 1
    out["log_duration"] = np.log(out.duration)
    out["severity_cat"] = sev_cat(out.severity)
    return out.reset_index(drop=True)


def build_impact_table(root, split, cache_dir="cache/v2p4"):
    f = os.path.join(cache_dir, f"{split}.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f), pd.read_parquet(f.replace(".parquet", "_onsets.parquet")), json.load(open(f.replace(".parquet", "_report.json")))
    os.makedirs(cache_dir, exist_ok=True)
    on = onset_targets(root, split)
    tab = build_table(root, split)[0]
    tier = tab.drop_duplicates(["scenario_id", "node_id"]).set_index(["scenario_id", "node_id"]).tier
    on["tier"] = [tier.get((a, b)) for a, b in zip(on.scenario_id, on.node_id)]
    on["onset_key"] = np.arange(len(on))
    cols = feature_columns(tab)
    keys = tab[["scenario_id", "node_id", "t"]].reset_index().rename(columns={"index": "row"})
    rows = keys.merge(on[["scenario_id", "node_id", "onset_day", "onset_key"]], on=["scenario_id", "node_id"])
    rows = rows[(rows.t < rows.onset_day) & (rows.t >= rows.onset_day - LOOKBACK)]
    # the node must be in the Phase 1 risk set at t and t must precede THIS onset with no other onset in between
    prev = on.sort_values("onset_day").groupby(["scenario_id", "node_id"]).onset_day.shift()
    on["prev_onset"] = prev.reindex(on.index)
    rows = rows.merge(on[["onset_key", "prev_onset"]], on="onset_key")
    rows = rows[~(rows.t < rows.prev_onset.fillna(-1))].drop(columns="prev_onset")
    feats = tab.loc[rows.row.to_numpy(), [c for c in cols if c != "tier"] + ["tier"]].reset_index(drop=True)
    rows = pd.concat([rows.drop(columns="row").reset_index(drop=True), feats], axis=1)
    rows = rows.merge(on[["onset_key"] + TARGETS + ["split"]], on="onset_key")
    rows["lead"] = rows.onset_day - rows.t                     # analysis only, never a feature
    rows["w"] = 1.0 / rows.groupby("onset_key").onset_key.transform("size")
    used = set(rows.onset_key)
    rep = dict(split=split, onsets=int(len(on)), onsets_with_prediction_rows=int(len(used)), excluded_no_row=int(len(on) - len(used)),
               rows=int(len(rows)), by_type=on.event_type.value_counts().to_dict(), by_tier=on.tier.value_counts().to_dict(),
               multi_event_same_day=int((on.n_same_day > 1).sum()))
    rows.to_parquet(f, index=False); on.to_parquet(f.replace(".parquet", "_onsets.parquet"), index=False)
    json.dump(rep, open(f.replace(".parquet", "_report.json"), "w"), indent=1)
    return rows, on, rep


def check_impact_rows(rows, onsets):
    assert (rows.t < rows.onset_day).all(), "prediction day not before onset"
    assert (rows.onset_day - rows.t <= LOOKBACK).all()
    assert not rows.duplicated(["scenario_id", "node_id", "t", "onset_key"]).any()
    assert np.allclose(rows.groupby("onset_key").w.sum(), 1.0)
    for tier, types in APPLICABLE.items():
        assert onsets[onsets.tier == tier].event_type.isin(types).all(), f"type not applicable to {tier}"
    assert onsets.severity.between(0, 1).all()
    d = onsets[~onsets.permanent]
    assert (d.duration > 0).all()
    assert (onsets[onsets.permanent].event_type == "discontinuation").all()
