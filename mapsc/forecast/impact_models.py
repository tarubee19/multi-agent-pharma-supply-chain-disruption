"""
Phase 4 - conditional impact models: severity (= simulator capacity loss), log-duration and the full event parameter
vector, conditional on event type and prediction-time features.

Methods
  historical   joint empirical draw of a whole training event of the same type (and tier)
  mean         ridge point prediction (no uncertainty) - baseline B
  quantile     HGB quantile regressors at QS (evaluation of quantile accuracy only)
  joint        HGB median models + JOINT residual pairs (severity, log-duration) from held-out validation events of the same
               type; the other parameters (ramps, reject, lead-time multiplier) come from the same residual event -> D (proposed)
  independent  as `joint` but the two residuals come from different events -> C (dependence broken)
All draws are clipped to the type's simulator catalogue bounds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..sim import pharmasim as ps
from .impact_dataset import TYPES

QS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
SEED = 0
PARAMS = ["severity", "log_duration", "theta_down", "theta_up", "reject_rate", "leadtime_mult", "transit_loss"]


def bounds(etype):
    """Physical bounds from the v1 catalogue: severity = 1 - floor (or loss for logistics); duration range."""
    e = ps.EVENT_TYPES[etype]
    if etype == "logistics_disruption":
        sev = (e["loss"][0], e["loss"][1])
    elif etype == "discontinuation":
        return (1.0, 1.0), None
    else:
        sev = (1 - e["floor"][1] - 0.1, 1.0)          # v2 health shift can push floor up to 0.1 below the catalogue minimum
    return (max(sev[0], 0.0), sev[1]), (np.log(e["dur"][0]), np.log(e["dur"][1]))


def _design(cols):
    num = [c for c in cols if c not in ("tier", "region", "event_type")]
    return ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                                                ("sc", StandardScaler())]), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), ["event_type", "tier", "region"])], sparse_threshold=0)


class ImpactModel:
    def __init__(self, method="joint", cols=None):
        self.method, self.cols = method, cols
        self.med, self.qmod, self.pool, self.resid = {}, {}, {}, {}
        self.spread = 1.0

    @staticmethod
    def _targets(d):
        return {"severity": d.severity.to_numpy(), "log_duration": d.log_duration.to_numpy()}

    def fit(self, rows, resid_rows=None):
        d = rows[rows.event_type != "discontinuation"]
        X = d[self.cols + ["event_type"]]; w = d.w.to_numpy()
        ev = rows.drop_duplicates("onset_key")
        for k in TYPES:                                                   # historical joint pools (one row per onset)
            self.pool[k] = ev[ev.event_type == k][["tier"] + PARAMS].reset_index(drop=True)
        if self.method == "historical":
            return self
        for name, y in self._targets(d).items():
            if self.method == "mean":
                m = Pipeline([("pre", _design(self.cols)), ("r", Ridge(alpha=10.0))])
                m.fit(X, y, r__sample_weight=w); self.med[name] = m
            else:
                m = Pipeline([("pre", _design(self.cols)), ("r", HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_leaf_nodes=15,
                                                                                               min_samples_leaf=100, max_iter=300, learning_rate=0.05,
                                                                                               random_state=SEED))])
                m.fit(X, y, r__sample_weight=w); self.med[name] = m
                if self.method == "quantile":
                    for q in QS:
                        if q == 0.5:
                            continue
                        mq = Pipeline([("pre", _design(self.cols)), ("r", HistGradientBoostingRegressor(loss="quantile", quantile=q, max_leaf_nodes=15,
                                                                                                        min_samples_leaf=100, max_iter=200,
                                                                                                        learning_rate=0.05, random_state=SEED))])
                        mq.fit(X, y, r__sample_weight=w); self.qmod[(name, q)] = mq
        if self.method in ("joint", "independent"):
            self.fit_residual_pool(resid_rows if resid_rows is not None else rows)
        return self

    def fit_residual_pool(self, r):
        """Residual pairs (severity, log-duration) per onset, averaged over its prediction rows, from HELD-OUT rows."""
        r = r[r.event_type != "discontinuation"]
        pr = {n: m.predict(r[self.cols + ["event_type"]]) for n, m in self.med.items()}
        rr = r.assign(res_sev=r.severity - pr["severity"], res_dur=r.log_duration - pr["log_duration"])
        rr = rr.groupby("onset_key").agg(event_type=("event_type", "first"), res_sev=("res_sev", "mean"), res_dur=("res_dur", "mean"),
                                         **{p: (p, "first") for p in PARAMS[2:]})
        self.resid = {k: rr[rr.event_type == k].reset_index(drop=True) for k in TYPES}
        return self

    def median(self, X):
        if self.method == "historical":
            out = pd.DataFrame(index=X.index, columns=["severity", "log_duration"], dtype=float)
            for k in TYPES:
                m = X.event_type == k
                if m.any() and len(self.pool[k]):
                    out.loc[m, "severity"] = self.pool[k].severity.median(); out.loc[m, "log_duration"] = self.pool[k].log_duration.median()
            return out
        Z = X[self.cols + ["event_type"]]
        return pd.DataFrame({n: m.predict(Z) for n, m in self.med.items()}, index=X.index)

    def quantiles(self, X, name):
        Z = X[self.cols + ["event_type"]]
        return {q: (self.med[name].predict(Z) if q == 0.5 else self.qmod[(name, q)].predict(Z)) for q in QS}

    def sample(self, X, n, rng):
        """n joint draws per row of X (needs event_type, tier and feature columns). Returns DataFrame with draw index."""
        out = []
        base = self.median(X) if self.method != "historical" else None
        for i, (ix, r) in enumerate(X.iterrows()):
            k = r.event_type
            if k == "discontinuation":
                out.append(pd.DataFrame(dict(row=ix, draw=np.arange(n), severity=1.0, log_duration=np.nan, permanent=True)))
                continue
            sb, db = bounds(k)
            if self.method == "historical":
                pool = self.pool[k]
                pt = pool[pool.tier == r.tier] if (pool.tier == r.tier).sum() >= 30 else pool
                j = rng.integers(0, len(pt), n); d = pt.iloc[j].reset_index(drop=True)
                sev, ldur = d.severity.to_numpy(), d.log_duration.to_numpy()
            elif self.method == "mean":
                d = self.pool[k].iloc[rng.integers(0, len(self.pool[k]), n)].reset_index(drop=True)
                sev = np.full(n, base.at[ix, "severity"]); ldur = np.full(n, base.at[ix, "log_duration"])
            else:
                pool = self.resid[k]
                j = rng.integers(0, len(pool), n); d = pool.iloc[j].reset_index(drop=True)
                rs = d.res_sev.to_numpy() * self.spread
                rd = (pool.res_dur.to_numpy()[rng.integers(0, len(pool), n)] if self.method == "independent" else d.res_dur.to_numpy()) * self.spread
                sev = base.at[ix, "severity"] + rs; ldur = base.at[ix, "log_duration"] + rd
            sev = np.clip(sev, *sb); ldur = np.clip(ldur, *db)
            o = pd.DataFrame(dict(row=ix, draw=np.arange(n), severity=sev, log_duration=ldur, permanent=False))
            for p in PARAMS[2:]:
                o[p] = d[p].to_numpy() if p in d else np.nan
            out.append(o)
        res = pd.concat(out, ignore_index=True)
        res["duration"] = np.round(np.exp(res.log_duration))
        return res
