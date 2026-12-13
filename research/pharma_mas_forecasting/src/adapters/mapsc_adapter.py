"""Adapter to the existing MAPSC package (imported, never copied or modified).

Reused UNCHANGED: mapsc.forecast.dataset.build_table (as-of features + Phase 1 labels), mapsc.forecast.labels,
mapsc.forecast.evaluate (ECE etc.), mapsc.agents_v2.fusion.group_of (feature ownership by specialist).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", ".."))            # research/pharma_mas_forecasting
REPO = os.path.abspath(os.path.join(PKG, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mapsc.agents_v2.fusion import group_of  # noqa: E402
from mapsc.forecast.dataset import build_table, feature_columns  # noqa: E402
from mapsc.forecast.labels import HORIZONS  # noqa: E402

DATA_ROOT = os.path.join(REPO, "data_v2")
CACHE = os.path.join(PKG, "data", "cache", "tables")
HOLDOUT_ROOT = os.path.join(PKG, "data", "cache", "holdout_v2x")   # separately versioned extension (fresh seeds)
KEYS = ["scenario_id", "node_id", "tier", "region", "t"]
SPECIALISTS = ("weather", "logistics", "operations", "regulatory", "financial", "network")


G2DIR = os.path.join(PKG, "data", "g2")


def table(split, root=None, tag=None, gen=None, **kw):
    if (gen if gen is not None else os.environ.get("GEN")) == "g2":                      # second generator lineage (Phase 4): tables are written directly by src/generator2
        X = pd.read_parquet(os.path.join(G2DIR, f"{split}.parquet")); d = kw.get("days")
        return (X[X.t.isin(d)] if d is not None else X).reset_index(drop=True)
    root = root or (HOLDOUT_ROOT if split.startswith("holdout") else DATA_ROOT)
    X, rep = build_table(root, split, cache_dir=CACHE, tag=tag, **kw)
    return X


def specialist_columns(cols):
    """Partition feature columns among the six specialists. The Phase 7R 'corroboration' group (rumour / duplicate /
    source-count / resolution-confidence / event-report alert features) is a COORDINATOR-level group; for the
    information-equivalence requirement we assign each such column to a specialist by content (documented in
    docs/architecture.md), so that every model family sees exactly the same 150 columns."""
    g = {s: [] for s in SPECIALISTS}
    orphan = []
    for c in cols:
        k = group_of(c)
        if k == "corroboration":
            k = "regulatory" if c.startswith(("al_rumour", "al_res_conf", "al_dups")) else "operations" \
                if c.startswith("al_eventrep") else "network"
        k = {"buyer_books": "operations", "propagation": "network"}.get(k, k)
        if k in g:
            g[k].append(c)
        else:
            orphan.append(c)
    return g, orphan


def feature_cols(X):
    return [c for c in feature_columns(X) if c not in ("tier", "region")] + ["tier", "region"]


def to_matrix(X, cols):
    """Numeric matrix (tier/region one-hot, NaN kept: models handle missing values natively)."""
    num = [c for c in cols if c not in ("tier", "region")]
    M = X[num].astype(np.float32).to_numpy()
    extra = []
    if "tier" in cols:
        extra.append((X["tier"] == "api_supplier").to_numpy(np.float32)[:, None])
    if "region" in cols:
        extra.append(np.stack([(X["region"] == r).to_numpy(np.float32) for r in ("CN", "EU", "IN", "PR", "US")], 1))
    return np.hstack([M] + extra) if extra else M


def matrix_names(cols):
    num = [c for c in cols if c not in ("tier", "region")]
    return num + (["tier_api"] if "tier" in cols else []) + ([f"region_{r}" for r in ("CN", "EU", "IN", "PR", "US")] if "region" in cols else [])
