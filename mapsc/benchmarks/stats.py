"""Paired, network-clustered statistics (spec §13)."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

MIN_PAIRS = 10


def paired_bootstrap(a, b, B=2000, seed=0):
    """Per-network values a, b (same networks, same order) -> mean difference a - b with a 95 % percentile interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return dict(n=0, mean_diff=float("nan"), sd_diff=float("nan"), ci_low=float("nan"), ci_high=float("nan"))
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return dict(n=int(len(d)), mean_diff=float(d.mean()), sd_diff=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)))


def wilcoxon_test(a, b):
    """Signed-rank test, or the reason it is unsuitable."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    nz = int((np.abs(d) > 1e-12).sum())
    if nz < MIN_PAIRS:
        return dict(p=None, note=f"not used: only {nz} non-zero paired differences")
    if nz < 0.5 * len(d):
        return dict(p=None, note=f"not used: {len(d) - nz} of {len(d)} pairs are tied")
    return dict(p=float(wilcoxon(d[np.abs(d) > 1e-12]).pvalue), note="")


def holm(pvalues: dict):
    """Holm step-down adjusted p-values for a family {name: p}."""
    items = sorted((p, k) for k, p in pvalues.items() if p is not None)
    out, running, m = {}, 0.0, len(items)
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cluster_bootstrap_diff(groups, y, pa, pb, metric, B=1000, seed=0):
    """metric(y, p, weights) difference a - b, resampling networks."""
    ug, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        if y[w > 0].sum() == 0:
            continue
        vals.append(metric(y, pa, w) - metric(y, pb, w))
    vals = np.array(vals)
    full = metric(y, pa, None) - metric(y, pb, None)
    p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return dict(diff=float(full), ci_low=float(np.percentile(vals, 2.5)), ci_high=float(np.percentile(vals, 97.5)),
                p_boot=float(min(1.0, max(p, 1 / len(vals)))), B=len(vals), clusters=int(len(ug)))


class _Ranked:
    """One model's probabilities, sorted once so that weighted AUPRC / AUROC cost O(n) per bootstrap draw."""

    def __init__(self, y, p):
        p = np.asarray(p)
        self.order = np.argsort(-p, kind="mergesort")
        sp = p[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(sp)), len(sp) - 1]            # last row of each tied score
        self.y = np.asarray(y)[self.order].astype(float)
        q = np.clip(p.astype(float), np.finfo(p.dtype).eps, 1 - np.finfo(p.dtype).eps)
        self.ll = -np.where(np.asarray(y) == 1, np.log(q), np.log1p(-q))
        self.br = (p.astype(float) - y) ** 2

    def metrics(self, w):
        ws = w[self.order]
        tot = np.cumsum(ws)[self.ends]
        tp = np.cumsum(ws * self.y)[self.ends]
        fp = tot - tp
        pos, neg = tp[-1], fp[-1]
        auprc = float((np.diff(tp, prepend=0.0) * (tp / np.maximum(tot, 1e-300))).sum() / pos)
        tp0, fp0 = np.r_[0.0, tp], np.r_[0.0, fp]
        auroc = float((np.diff(fp0) * (tp0[1:] + tp0[:-1]) / 2).sum() / (pos * neg))
        n = w.sum()
        return dict(auroc=auroc, auprc=auprc, log_loss=float(w @ self.ll) / n, brier=float(w @ self.br) / n)


def cluster_bootstrap_metrics(groups, y, preds: dict, reference: str, B=1000, seed=0):
    """Network-cluster bootstrap: per-model 95 % intervals and paired (reference - other) differences, same draws.

    Only one weight vector of length n is held at a time; no resample matrix is built.
    """
    y = np.asarray(y).astype(int)
    ug, inv = np.unique(groups, return_inverse=True)
    ranked = {k: _Ranked(y, p) for k, p in preds.items()}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in preds}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        if not 0 < w @ y < w.sum():
            continue
        for k, r in ranked.items():
            draws[k].append(r.metrics(w))
    point = {k: r.metrics(np.ones(len(y))) for k, r in ranked.items()}
    pct = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    ci = {k: {m: pct([d[m] for d in draws[k]]) for m in point[k]} for k in preds}
    paired = {}
    for k in preds:
        if k == reference:
            continue
        out = {}
        for m in point[k]:
            v = np.array([a[m] - b[m] for a, b in zip(draws[reference], draws[k])])
            lo, hi = pct(v)
            out[m] = dict(diff=point[reference][m] - point[k][m], ci_low=lo, ci_high=hi,
                          p_boot=float(min(1.0, max(2 * min((v <= 0).mean(), (v >= 0).mean()), 1 / len(v)))),
                          B=len(v), clusters=int(len(ug)))
        paired[f"{reference} - {k}"] = out
    return point, ci, paired
