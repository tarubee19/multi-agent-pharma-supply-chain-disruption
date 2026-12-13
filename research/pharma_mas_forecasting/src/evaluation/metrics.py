"""Forecast + early-warning metrics and paired network-level statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from ..adapters import mapsc_adapter as A  # noqa: F401  (sets sys.path)
from mapsc.forecast.evaluate import ece, cal_intercept_slope  # reused unchanged

EPS = 1e-6


def clip(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logloss_vec(y, p):
    p = clip(p); y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def forecast_metrics(y, p, thr=None):
    y = np.asarray(y).astype(int); p = clip(p)
    out = dict(n=len(y), pos=int(y.sum()), base=float(y.mean()), auroc=float(roc_auc_score(y, p)),
               auprc=float(average_precision_score(y, p)), brier=float(np.mean((p - y) ** 2)),
               log_loss=float(logloss_vec(y, p).mean()), ece=float(ece(y, p, 15, "quantile")))
    try:
        out["cal_intercept"], out["cal_slope"] = [float(v) for v in cal_intercept_slope(y, p)]
    except Exception:
        out["cal_intercept"] = out["cal_slope"] = float("nan")
    if thr is not None:
        yh = (p >= thr).astype(int)
        out.update(thr=float(thr), precision=float(precision_score(y, yh, zero_division=0)),
                   recall=float(recall_score(y, yh, zero_division=0)), f1=float(f1_score(y, yh, zero_division=0)),
                   alert_rate=float(yh.mean()))
    return out


def budget_threshold(p, frac=0.05):
    """Alert threshold = (1-frac) quantile of predicted probabilities (set on VALIDATION, then frozen)."""
    return float(np.quantile(p, 1 - frac))


# ------------------------------------------------------------------------------ paired network-level bootstrap
class PairedBoot:
    """Paired network-cluster bootstrap for a set of prediction vectors on identical rows.
    logloss/brier: exact from per-network sums. auroc/auprc: weighted ranking metrics on resampled networks."""

    def __init__(self, groups, y, B=1000, B_rank=200, seed=0):
        self.y = np.asarray(y).astype(int)
        self.ug, self.gi = np.unique(groups, return_inverse=True)
        self.k = len(self.ug)
        rng = np.random.default_rng(seed)
        self.idx = rng.integers(0, self.k, (B, self.k))
        self.idx_rank = self.idx[:B_rank]
        self.n_g = np.bincount(self.gi, minlength=self.k).astype(float)

    def _sums(self, v):
        return np.bincount(self.gi, weights=v, minlength=self.k)

    def diff_sum_metric(self, pa, pb, kind):
        f = (lambda p: logloss_vec(self.y, p)) if kind == "log_loss" else (lambda p: (clip(p) - self.y) ** 2)
        d = self._sums(f(pa) - f(pb))
        S = d[self.idx].sum(1); N = self.n_g[self.idx].sum(1)
        return float(d.sum() / self.n_g.sum()), S / N

    def diff_rank_metric(self, pa, pb, kind):
        fn = roc_auc_score if kind == "auroc" else average_precision_score
        full = fn(self.y, pa) - fn(self.y, pb)
        vals = []
        for ix in self.idx_rank:
            w = np.bincount(ix, minlength=self.k)[self.gi].astype(float)
            if self.y[w > 0].sum() == 0:
                continue
            m = w > 0
            vals.append(fn(self.y[m], pa[m], sample_weight=w[m]) - fn(self.y[m], pb[m], sample_weight=w[m]))
        return float(full), np.array(vals)

    def compare(self, pa, pb, kinds=("log_loss", "brier", "auroc", "auprc")):
        out = {}
        for kd in kinds:
            d, v = self.diff_sum_metric(pa, pb, kd) if kd in ("log_loss", "brier") else self.diff_rank_metric(pa, pb, kd)
            lo, hi = np.percentile(v, [2.5, 97.5])
            p = float(min(1.0, max(2 * min((v <= 0).mean(), (v >= 0).mean()), 1.0 / len(v))))
            sd = float(np.std(v)) or float("nan")
            out[kd] = dict(diff=d, ci_low=float(lo), ci_high=float(hi), p_boot=p, effect_z=float(d / sd) if sd == sd else float("nan"))
        return out


def holm(pvals: dict):
    items = sorted((p, k) for k, p in pvals.items() if p is not None and p == p)
    out, run, m = {}, 0.0, len(items)
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


# ------------------------------------------------------------------------------ early warning (event level)
def early_warning(df, p, thr, onsets, lookback=60, days_per_month=30.0):
    """df: eligible weekly rows [scenario_id,node_id,t,days_to_onset]; p: probabilities for the horizon-`lookback`-compatible
    model; thr: alert threshold fixed on validation. onsets: ground-truth DataFrame [scenario_id,node_id,onset_day,event_type]
    (EVALUATION ONLY). Event recall = share of onsets (onset_day >= lookback+6) with >=1 alert on an eligible weekly day in
    [onset-lookback, onset-1]; lead = onset - first such alert. Warning precision = share of alerts followed by an onset within
    `lookback` days. False alerts per supplier-month = alerts not followed by an onset within lookback / eligible node-months."""
    from mapsc.forecast.evaluate import lead_times
    d = df[["scenario_id", "node_id", "t", "days_to_onset"]].copy(); d["warn"] = np.asarray(p) >= thr
    w = d[d.warn]
    tp = ((w.days_to_onset > 0) & (w.days_to_onset <= lookback)).to_numpy()
    node_months = len(d) * 7.0 / days_per_month / 1.0 / max(1, 1) / 1.0
    node_months = len(d) * 7.0 / 30.0 / 30.0 * 30.0 / 7.0 * 7.0 / 30.0 if False else len(d) * 7.0 / days_per_month
    rows = lead_times(df[["scenario_id", "node_id", "t"]], np.asarray(p), thr, onsets, lookback)
    L = np.array([r["lead"] for r in rows], float)
    return dict(n_events=int(len(L)), event_recall=float(np.isfinite(L).mean()) if len(L) else float("nan"),
                missed_event_rate=float(1 - np.isfinite(L).mean()) if len(L) else float("nan"),
                median_lead_days=float(np.nanmedian(L)) if np.isfinite(L).any() else float("nan"),
                warning_precision=float(tp.mean()) if len(w) else float("nan"), n_warnings=int(len(w)),
                false_alerts_per_supplier_month=float((~tp).sum() / node_months))
