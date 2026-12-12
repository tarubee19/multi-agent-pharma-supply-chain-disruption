"""Split guard, observable loaders and scoring-only event truth.

Every benchmark loader goes through `check_split`: only train and val can be read, plus `test` after the one-off
unlock of spec §18.9 (environment variable BENCH_UNLOCK_TEST). `test_ood_*` stay locked.
Functions prefixed `truth_` read hidden labels and are for SCORING only; no detector or policy may call them.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ..forecast.dataset import load_tables
from ..forecast.labels import node_episodes

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data_v2")
CACHE = os.path.join(ROOT, "cache", "benchmark")
OUT = os.path.join(ROOT, "results", "benchmark")
UNLOCK_TEST = os.environ.get("BENCH_UNLOCK_TEST") == "final-2026-12-12"      # spec §18.9, owner decision 12 Dec 2026
ALLOWED = ("train", "val") + (("test",) if UNLOCK_TEST else ())
SPLIT = os.environ.get("BENCH_SPLIT", "val")                                # split an experiment script reports on
PFX = "" if SPLIT == "val" else SPLIT + "_"                                 # prefix of result files for a non-val split
CACHE_VAL = CACHE                                                          # frozen val artefacts (models, selections)
if SPLIT != "val":
    CACHE = os.path.join(ROOT, "cache", f"benchmark_{SPLIT}")
BUYER = "BUYER"
T = 730
ONSET_LO, ONSET_HI = 180, 669                     # eligible onsets (spec §4)
GRID = np.arange(6, T, 7)                         # weekly prediction days (Phase 3 forecasting grid)
HOOKS = np.arange(2, T, 7)                        # weekly simulator hook days (detection / recovery decision grid)


class SplitLocked(RuntimeError):
    pass


def check_split(split: str) -> str:
    if split not in ALLOWED:
        raise SplitLocked(f"split '{split}' is locked for this stage; only {ALLOWED} may be read")
    return split


def sid(split, i):
    return f"{split}-{i:05d}"


def tables(split: str) -> dict:
    """Static input tables (signals, alerts, nodes, links, products, dependencies) of an allowed split."""
    return load_tables(DATA, check_split(split))


def subset(tb: dict, ids) -> dict:
    ids = set(ids)
    return {k: v[v.scenario_id.isin(ids)] for k, v in tb.items()}


def daily(split: str, name: str, columns, ids=None) -> pd.DataFrame:
    """Selected columns of a daily table. Hidden (true_/label_) columns are refused unless `privileged` is used."""
    bad = [c for c in columns if c.startswith(("true_", "label_"))]
    if bad:
        raise PermissionError(f"hidden columns requested: {bad}")
    return _read_daily(split, name, columns, ids)


def privileged_daily(split: str, name: str, columns, ids=None) -> pd.DataFrame:
    """Hidden physical state. ONLY for the clearly labelled `beat_oracle_inv` diagnostic and synthetic validation.
    Labels stay forbidden."""
    if any(c.startswith("label_") for c in columns):
        raise PermissionError("labels are never an input")
    return _read_daily(split, name, columns, ids)


def _read_daily(split, name, columns, ids):
    path = os.path.join(DATA, check_split(split), name)
    flt = None if ids is None else [("scenario_id", "in", list(ids))]
    return pd.read_parquet(path, columns=list(columns), filters=flt)


# ------------------------------------------------------------------------------------------------ network graph
def graph(tb: dict, scenario_id: str) -> dict:
    """Observable supplier-buyer graph: API (tier 0) -> manufacturer (tier 1) -> BUYER (tier 2)."""
    n = tb["nodes_v2"][tb["nodes_v2"].scenario_id == scenario_id]
    ids = sorted(n.node_id)
    mm = pd.read_parquet(os.path.join(DATA, scenario_id.split("-")[0], "mfr_molecule.parquet"),
                         filters=[("scenario_id", "==", scenario_id)])
    mfr = [x for x in ids if x.startswith("MFR")]
    api = [x for x in ids if x.startswith("API")]
    edges = sorted({(a, m) for m, a in zip(mm.manufacturer, mm.api_supplier)}) + [(m, BUYER) for m in mfr]
    tier = {**{a: 0 for a in api}, **{m: 1 for m in mfr}, BUYER: 2}
    region = dict(zip(n.node_id, n.region))
    return dict(nodes=api + mfr, mfr=mfr, api=api, edges=edges, tier=tier, region=region)


# ------------------------------------------------------------------------------------------------ scoring truth
def truth_events(split: str, ids, graphs: dict):
    """Eligible disruption events with true supplier and edge sets, plus per-node active masks (SCORING ONLY)."""
    ev = pd.read_parquet(os.path.join(DATA, check_split(split), "events.parquet"),
                         filters=[("scenario_id", "in", list(ids))])
    events, active = [], {}
    for s in ids:
        g = graphs[s]
        eps = node_episodes(ev[ev.scenario_id == s], g["nodes"])
        regional = {}
        for n in g["nodes"]:
            a, onsets, types = eps[n]
            active[(s, n)] = a
            for d, ty in zip(onsets, types):
                if not ONSET_LO <= d <= ONSET_HI:
                    continue
                if ty == "natural_disaster":
                    regional.setdefault((d, g["region"][n]), []).append(n)
                else:
                    events.append((s, d, ty, [n]))
        events += [(s, d, "natural_disaster", ns) for (d, _), ns in regional.items()]
    out = []
    for s, d, ty, ns in sorted(events):
        g = graphs[s]
        edges = {(u, v) for (u, v) in g["edges"] if u in ns}
        end = {n: _episode_end(active[(s, n)], d) for n in ns}
        out.append(dict(scenario_id=s, onset=int(d), type=ty, nodes=sorted(ns), edges=edges, end=int(max(end.values()))))
    return out, active


def _episode_end(a, onset):
    off = np.where(~a[onset:])[0]
    return onset + (int(off[0]) if len(off) else len(a) - onset)
