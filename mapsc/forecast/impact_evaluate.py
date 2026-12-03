"""
Phase 4 - evaluation utilities and the EVALUATION-ONLY perfect-information baseline.

PerfectInformation reads hidden event truth (events table). It must never be imported by scenarios.py or any
deployable interface (enforced by tests/test_v2_impact.py).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

LEVELS = (0.5, 0.8, 0.95)


# ------------------------------------------------------------------ distribution metrics
def coverage_from_samples(y, S, name, n_rows, n):
    M = S[name].to_numpy().reshape(n_rows, n)
    out = {}
    for lv in LEVELS:
        lo, hi = np.quantile(M, (1 - lv) / 2, axis=1), np.quantile(M, 1 - (1 - lv) / 2, axis=1)
        out[lv] = float(np.mean((y >= lo - 1e-9) & (y <= hi + 1e-9)))
    return out


def coverage_matrix(y, M):
    out = {}
    for lv in LEVELS:
        lo, hi = np.quantile(M, (1 - lv) / 2, axis=1), np.quantile(M, 1 - (1 - lv) / 2, axis=1)
        out[lv] = float(np.mean((y >= lo - 1e-9) & (y <= hi + 1e-9)))
    return out


def pinball(y, qpred: dict):
    return {q: float(np.mean(np.maximum(q * (y - p), (q - 1) * (y - p)))) for q, p in qpred.items()}


def quantiles_from_matrix(M, qs):
    return {q: np.quantile(M, q, axis=1) for q in qs}


def crps_samples(y, M):
    """CRPS from an ensemble (rows = cases): E|X - y| - 0.5 E|X - X'|."""
    M = np.sort(M, axis=1); n = M.shape[1]
    t1 = np.abs(M - y[:, None]).mean(1)
    i = np.arange(1, n + 1)
    t2 = (2 * (i - 1) - (n - 1)) @ M.T / (n * n)            # = 0.5 * E|X - X'|  (sorted-sample identity)
    return float(np.mean(t1 - t2))


def pit(y, M):
    return (M < y[:, None]).mean(1) + 0.5 * (M == y[:, None]).mean(1)


# ------------------------------------------------------------------ multiclass
def multiclass(y, P: pd.DataFrame, w=None):
    """y: true labels; P: probabilities over columns (0 for inapplicable)."""
    w = np.ones(len(y)) if w is None else np.asarray(w)
    cols = list(P.columns); Y = np.array([[1.0 if yy == c else 0.0 for c in cols] for yy in y])
    p_true = np.clip((P.to_numpy() * Y).sum(1), 1e-12, 1)
    ll = float(np.average(-np.log(p_true), weights=w))
    br = float(np.average(((P.to_numpy() - Y) ** 2).sum(1), weights=w))
    pred = np.array(cols)[P.to_numpy().argmax(1)]
    per = {}
    for c in cols:
        tp = float(w[(pred == c) & (y == c)].sum()); fp = float(w[(pred == c) & (y != c)].sum()); fn = float(w[(pred != c) & (y == c)].sum())
        if tp + fn > 0:
            per[c] = dict(support=float(w[y == c].sum()), precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn),
                          mean_p=float(np.average(P[c], weights=w)), freq=float(np.average(y == c, weights=w)))
    conf = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred"), values=w, aggfunc="sum").fillna(0)
    return dict(log_loss=ll, brier=br, accuracy=float(np.average(pred == y, weights=w)), per_class=per,
                confusion={str(k): {str(c): float(v) for c, v in r.items()} for k, r in conf.iterrows()})


def ovr_reliability(y, P, w=None, bins=8):
    w = np.ones(len(y)) if w is None else np.asarray(w)
    out = {}
    for c in P.columns:
        p = P[c].to_numpy(); yy = (np.asarray(y) == c).astype(float)
        if yy.sum() == 0 or p.max() == 0:
            continue
        q = np.unique(np.quantile(p[p > 0], np.linspace(0, 1, bins + 1)))
        b = np.clip(np.searchsorted(q, p, "right") - 1, 0, len(q) - 2)
        out[c] = [dict(mean_p=float(np.average(p[b == k], weights=w[b == k])), obs=float(np.average(yy[b == k], weights=w[b == k])), n=int((b == k).sum()))
                  for k in range(len(q) - 1) if (b == k).any() and w[b == k].sum() > 0]
    return out


def cluster_bootstrap_fn(groups, fn, B=200, seed=0):
    """fn(index_array) -> dict of scalars. Network-level resampling (clusters drawn with replacement)."""
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    rng = np.random.default_rng(seed)
    res = {}
    for _ in range(B):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        for k, v in fn(idx).items():
            res.setdefault(k, []).append(v)
    return {k: dict(lo=float(np.nanpercentile(v, 2.5)), hi=float(np.nanpercentile(v, 97.5))) for k, v in res.items()} | {"_clusters": len(ug), "_B": B}


# ------------------------------------------------------------------ perfect information (evaluation only)
class PerfectInformation:
    """Realised supply events of a network with onset in (t, t+H], with their TRUE parameters, as v1 simulator events.
    Hidden truth -> evaluation reference only."""

    def __init__(self, root, split):
        self.ev = pd.read_parquet(os.path.join(root, split, "events.parquet"))
        self.ev = self.ev[self.ev.category == "supply"]

    def events(self, scenario_id, t, H=60):
        e = self.ev[(self.ev.scenario_id == scenario_id) & (self.ev.start_day > t) & (self.ev.start_day <= t + H)]
        out = []
        for r in e.itertuples():
            d = dict(type=r.event_type, category="supply", tier=r.tier, node=r.root_node, start=int(r.start_day),
                     end=None if r.end_day != r.end_day or r.end_day is None else int(r.end_day))
            if r.capacity_floor == r.capacity_floor and r.capacity_floor is not None:
                d.update(floor=float(r.capacity_floor), theta_down=float(r.theta_down), theta_up=float(r.theta_up))
            if r.event_type == "quality_failure":
                d["reject"] = float(r.reject_rate)
            if r.event_type == "logistics_disruption":
                d.update(lt_mult=float(r.leadtime_mult), loss=float(r.transit_loss))
            d["_hit_nodes"] = json.loads(r.hit_nodes)
            out.append(d)
        return out


def oracle_occurrence_generator(gen, onsets, scenario_id, t, H=60):
    """EVALUATION ONLY: a copy of a ScenarioGenerator whose node risk is replaced by the realised Phase 1 onsets in
    (t, t+H] (occurrence, timing interval and type known; impacts still sampled from the model). Isolates the
    contribution of impact modelling from risk forecasting. Lives here so scenarios.py never sees hidden truth."""
    import copy
    from .scenarios import TYPES
    g = copy.copy(gen)
    real = onsets[(onsets.scenario_id == scenario_id) & (onsets.onset_day > t) & (onsets.onset_day <= t + H)]
    real = real.sort_values("onset_day").drop_duplicates("node_id")
    orig = gen.node_risk

    def node_risk(tables, tt, fc, *a, **k):
        R, Ft, rep = orig(tables, tt, fc, *a, **k)
        rr = real.set_index("node_id")
        for i, nid in enumerate(R.node_id):
            on = nid in rr.index
            off = int(rr.loc[nid, "onset_day"] - t) if on else None
            for j, (lo, hi, lab) in enumerate([(1, 7, "p_1_7"), (8, 14, "p_8_14"), (15, 30, "p_15_30"), (31, 60, "p_31_60")]):
                R.loc[i, lab] = 0.999 if on and lo <= off <= hi else 0.0
            for HH in (7, 14, 30, 60):
                R.loc[i, f"F_{HH}"] = 0.999 if on and off <= HH else 0.0
            R.loc[i, "p_none_60"] = 0.001 if on else 1.0
            for kk in TYPES:
                R.loc[i, f"q_{kk}"] = (1.0 if on and rr.loc[nid, "event_type"] == kk else 0.0) if on else R.loc[i, f"q_{kk}"]
        return R, Ft, rep
    g.node_risk = node_risk
    return g
