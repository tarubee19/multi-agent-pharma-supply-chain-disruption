"""
Phase 3 - metrics: discrimination, probability quality, alert budgets, event lead time, cluster bootstrap.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from .calibration import logit


def ece(y, p, bins=15, strategy="quantile"):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    else:
        edges = np.linspace(0, p.max() + 1e-12, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, "right") - 1, 0, len(edges) - 2)
    e = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(y, p, bins=15):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, "right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            n = int(m.sum()); k = float(np.asarray(y)[m].sum())
            out.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]), n=n, mean_p=float(p[m].mean()), obs=k / n))
    return out


def cal_intercept_slope(y, p):
    z = logit(p); y = np.asarray(y).astype(int)
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y).coef_[0, 0])
    f = lambda a: (1 / (1 + np.exp(-(a + z)))).mean() - y.mean()
    try:
        inter = float(brentq(f, -10, 10))
    except ValueError:
        inter = float("nan")
    return inter, slope


def core(y, p, w=None):
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    br = float(np.average(y, weights=w))
    out = dict(n=int(len(y)), positives=int(y.sum()), base_rate=br,
               auroc=float(roc_auc_score(y, p, sample_weight=w)), auprc=float(average_precision_score(y, p, sample_weight=w)),
               brier=float(np.average((p - y) ** 2, weights=w)), log_loss=float(log_loss(y, p, sample_weight=w, labels=[0, 1])))
    out["auprc_lift"] = out["auprc"] / br
    return out


def full(y, p):
    out = core(y, p)
    out["ece_q15"] = ece(y, p, 15, "quantile"); out["ece_u10"] = ece(y, p, 10, "uniform")
    out["cal_intercept"], out["cal_slope"] = cal_intercept_slope(y, p)
    out["mean_p"] = float(np.mean(p))
    return out


def budget(df, p, y, fracs=(0.01, 0.05, 0.10)):
    """Per prediction day, flag the top k% of eligible nodes (within the split)."""
    out = {}
    d = df[["t"]].assign(p=p, y=np.asarray(y).astype(int))
    rank = d.groupby("t").p.rank(ascending=False, method="first")
    n_day = d.groupby("t").p.transform("size")
    for f in fracs:
        flag = rank <= np.ceil(f * n_day)
        tp = int((flag & (d.y == 1)).sum())
        out[f"top{int(f * 100)}pct"] = dict(recall=tp / max(int(d.y.sum()), 1), precision=tp / max(int(flag.sum()), 1),
                                            alerts_per_100=100 * float(flag.mean()), base_rate=float(d.y.mean()))
    return out


def at_threshold(p, y, thr):
    y = np.asarray(y).astype(int); a = p >= thr
    return dict(threshold=float(thr), recall=float((a & (y == 1)).sum() / max(y.sum(), 1)),
                precision=float((a & (y == 1)).sum() / max(a.sum(), 1)), alerts_per_100=float(100 * a.mean()), base_rate=float(y.mean()))


def lead_times(df, p, thr, onsets, lookback=60):
    """Event-level: earliest alarm on an eligible weekly prediction day in [onset-lookback, onset-1]."""
    d = df[["scenario_id", "node_id", "t"]].assign(a=p >= thr)
    d = d[d.a]
    al = {k: np.sort(g.t.to_numpy()) for k, g in d.groupby(["scenario_id", "node_id"])}
    rows = []
    for o in onsets.itertuples():
        if o.onset_day < lookback + 6:
            continue
        ts = al.get((o.scenario_id, o.node_id), np.array([]))
        m = ts[(ts >= o.onset_day - lookback) & (ts <= o.onset_day - 1)]
        rows.append(dict(type=o.event_type, lead=float(o.onset_day - m.min()) if len(m) else np.nan))
    return rows


def lead_summary(rows):
    L = np.array([r["lead"] for r in rows], float)
    return dict(onsets=len(L), warned_any=float(np.isfinite(L).mean()),
                **{f"warned_ge{k}d": float((L >= k).mean()) for k in (7, 14, 30, 60)},
                median_lead_if_warned=float(np.nanmedian(L)) if np.isfinite(L).any() else None)


def cluster_bootstrap(groups, y, preds: dict, B=200, seed=0, metrics=("auroc", "auprc", "brier", "log_loss")):
    """Network-cluster bootstrap: resample scenarios with replacement (as row weights). Paired across models."""
    ug, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    res = {k: {m: [] for m in metrics} for k in preds}
    y = np.asarray(y).astype(int)
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        if y[w > 0].sum() == 0:
            continue
        for k, p in preds.items():
            c = core(y, p, w)
            for m in metrics:
                res[k][m].append(c[m])
    out = {}
    for k in preds:
        out[k] = {m: dict(lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), sd=float(np.std(v))) for m, v in res[k].items()}
    names = list(preds)
    out["_paired"] = {}
    for a in names:
        for b in names:
            if a < b:
                for m in ("auprc", "brier"):
                    d = np.array(res[a][m]) - np.array(res[b][m])
                    out["_paired"][f"{a} - {b} | {m}"] = dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    out["_clusters"] = int(len(ug)); out["_B"] = B; out["_seed"] = seed
    return out


def within_node_auroc(df, p, y):
    """Mean AUROC computed inside each node that has both classes: time-varying discrimination only."""
    d = df[["scenario_id", "node_id"]].assign(p=p, y=np.asarray(y).astype(int))
    vals, ws = [], []
    for _, g in d.groupby(["scenario_id", "node_id"]):
        if 0 < g.y.sum() < len(g):
            vals.append(roc_auc_score(g.y, g.p)); ws.append(len(g))
    return dict(nodes=len(vals), mean=float(np.average(vals, weights=ws)) if vals else None)
