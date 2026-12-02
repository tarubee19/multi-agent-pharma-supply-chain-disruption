"""
Phase 3 - prediction table: one row per (supply node, weekly prediction day), features as of t + Phase 1 labels.

    tab, report = build_table("data_v2", "train")     # cached to cache/v2p3/<split>.parquet

Targets y7, y14, y30, y60 come unchanged from mapsc.forecast.labels (1 / 0 / -1 = ineligible or censored).
Rows where the node is in an active disruption at t are removed (they are outside every risk set); rows that are
censored only for some horizons are kept and masked per horizon (yH = -1).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from .features import KEYS, build_features
from .labels import HORIZONS, build_node_labels

DAYS = np.arange(6, 730, 7)                   # weekly prediction days
TARGETS = [f"y{H}" for H in HORIZONS]
STATIC_TABLES = ["signals", "alerts_v2", "nodes_v2", "nodes", "dependencies", "links", "products"]


def load_tables(root, split):
    return {k: pd.read_parquet(os.path.join(root, split, f"{k}.parquet")) for k in STATIC_TABLES}


def perturb_tables(tables, seed=0, drop_num=0.4, drop_alert=0.3, delay=10):
    """Validation-stress variant (OOD proxy built from validation data only)."""
    rng = np.random.default_rng(seed)
    t = dict(tables)
    s = t["signals"]; s = s[rng.random(len(s)) >= drop_num].copy()
    s["ingestion_time"] += delay; s["observation_time"] += delay
    a = t["alerts_v2"]; a = a[rng.random(len(a)) >= drop_alert].copy()
    a["ingestion_time"] += delay; a["observation_time"] += delay
    t["signals"], t["alerts_v2"] = s, a
    return t


def build_table(root, split, cache_dir="cache/v2p3", tables=None, tag=None, days=DAYS):
    name = tag or split
    f = os.path.join(cache_dir, f"{name}.parquet")
    if os.path.exists(f) and tables is None:
        return pd.read_parquet(f), json.load(open(f.replace(".parquet", "_report.json")))
    os.makedirs(cache_dir, exist_ok=True)
    lab = build_node_labels(root, split)
    meta = lab["meta"][["scenario_id", "node_id"]]
    tables = tables or load_tables(root, split)
    X = build_features(tables, meta, days)
    G, D = len(meta), len(days)
    for H in HORIZONS:
        X[f"y{H}"] = lab["y"][H][:, days].reshape(-1)
    X["eligible"] = lab["eligible"][:, days].reshape(-1)
    X["days_to_onset"] = lab["days_to_onset"][:, days].reshape(-1)       # analysis only, never a feature
    X["split"] = split
    rep = dict(split=split, nodes=G, prediction_days=D, node_days=int(G * D),
               removed_active=int((~X.eligible).sum()))
    X = X[X.eligible].drop(columns="eligible").reset_index(drop=True)
    for H in HORIZONS:
        rep[f"y{H}"] = dict(usable=int((X[f"y{H}"] >= 0).sum()), censored=int((X[f"y{H}"] < 0).sum()),
                            positives=int((X[f"y{H}"] == 1).sum()), base_rate=float((X[f"y{H}"] == 1).sum() / max((X[f"y{H}"] >= 0).sum(), 1)))
    rep["rows_kept"] = int(len(X))
    check_table(X)
    if tables is not None and tag is None:
        pass
    X.to_parquet(f, index=False)
    json.dump(rep, open(f.replace(".parquet", "_report.json"), "w"), indent=1)
    return X, rep


def check_table(X):
    """Integrity checks (raise on failure)."""
    assert not X.duplicated(["scenario_id", "node_id", "t"]).any(), "duplicate node-day rows"
    dto = X.days_to_onset.to_numpy()
    for H in HORIZONS:
        y = X[f"y{H}"].to_numpy()
        pos = (dto > 0) & (dto <= H)
        assert (y[pos] == 1).all() and (y[(y == 1)] == 1).all() and pos[y == 1].all(), f"label join mismatch H={H}"
        neg_known = ~pos & (X.t.to_numpy() + H <= 729)
        assert (y[neg_known] == 0).all(), f"negative label mismatch H={H}"
        assert (y[~pos & ~neg_known] == -1).all(), f"censored row not masked H={H}"
    from ..sim2.asof import is_hidden
    assert not any(is_hidden(c) for c in X.columns), "hidden column in table"


def feature_columns(X):
    return [c for c in X.columns if c not in KEYS + TARGETS + ["days_to_onset", "split"]] + ["tier", "region"]
