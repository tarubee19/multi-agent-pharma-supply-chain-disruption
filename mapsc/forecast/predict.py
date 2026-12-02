"""
Phase 3 -> Phase 4 interface.

    fc = RiskForecaster.load("results/v2/models/selected")
    out = fc.predict(tables, t)                 # tables: observable tables of a scenario/split, t: prediction day

Returns one row per (node, horizon):
    scenario_id, node_id, tier, t, horizon, p_cal, p_cal_monotone, p_raw, p_lo, p_hi, alert, model_version, calibration,
    asof_day, last_obs_operational, last_obs_quality, last_obs_financial, last_obs_alert
p_lo / p_hi: 95% Wilson interval of the observed event frequency in the validation reliability bin that contains
p_cal (an empirical calibration-uncertainty band, not a posterior). Nodes in an active disruption are not
filtered here - Phase 4 must apply the risk-set rule (only disruption-free nodes are forecast).
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd

from .features import build_features, observable_tables
from .train import proba


def _wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


class RiskForecaster:
    def __init__(self, models, calibrators, cols, bins, version, thresholds):
        self.models, self.calibrators, self.cols, self.bins = models, calibrators, cols, bins
        self.version, self.thresholds = version, thresholds

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        joblib.dump(dict(models=self.models, calibrators=self.calibrators), os.path.join(d, "forecaster.joblib"), compress=3)
        json.dump(dict(cols=self.cols, bins={str(k): v for k, v in self.bins.items()}, version=self.version,
                       thresholds={str(k): v for k, v in self.thresholds.items()}), open(os.path.join(d, "forecaster.json"), "w"), indent=1)

    @classmethod
    def load(cls, d):
        a = joblib.load(os.path.join(d, "forecaster.joblib")); m = json.load(open(os.path.join(d, "forecaster.json")))
        return cls(a["models"], a["calibrators"], m["cols"], {int(k): v for k, v in m["bins"].items()}, m["version"],
                   {int(k): v for k, v in m["thresholds"].items()})

    def predict_features(self, F):
        rows = []
        for H, model in self.models.items():
            pr = proba(model, F, self.cols)
            pc = self.calibrators[H].predict(pr)
            lo = np.zeros(len(pc)); hi = np.ones(len(pc))
            for b in self.bins[H]:
                m = (pc >= b["lo"]) & (pc <= b["hi"])
                l, h = _wilson(round(b["obs"] * b["n"]), b["n"]); lo[m] = l; hi[m] = h
            rows.append(F[["scenario_id", "node_id", "tier", "t"]].assign(horizon=H, p_cal=pc, p_raw=pr, p_lo=lo, p_hi=hi,
                                                                       alert=pc >= self.thresholds[H], model_version=self.version,
                                                                       calibration=self.calibrators[H].method))
        out = pd.concat(rows, ignore_index=True).sort_values(["scenario_id", "node_id", "t", "horizon"], kind="stable")
        # separate per-horizon models can violate P(T<=7) <= P(T<=14) <= ... (~2% of test node-days);
        # p_cal_monotone is the running maximum over horizons, which a cumulative probability must satisfy
        out["p_cal_monotone"] = out.groupby(["scenario_id", "node_id", "t"]).p_cal.cummax()
        return out.reset_index(drop=True)

    def predict(self, tables, t, node_index=None):
        t_obs = observable_tables(tables)
        if node_index is None:
            node_index = t_obs["nodes_v2"][["scenario_id", "node_id"]].sort_values(["scenario_id", "node_id"])
        F = build_features(tables, node_index, [t])
        out = self.predict_features(F)
        # provenance: latest observation_time <= t per family for each node
        s = t_obs["signals"]; s = s[s.observation_time <= t]
        prov = s.groupby(["scenario_id", "entity", "family"]).observation_time.max().unstack()
        a = t_obs["alerts_v2"]; a = a[a.observation_time <= t]
        last_a = a.groupby(["scenario_id", "entity"]).observation_time.max()
        out["asof_day"] = t
        for fam in ("operational", "quality", "financial"):
            col = prov[fam] if fam in prov else pd.Series(dtype=float)
            out[f"last_obs_{fam}"] = [col.get((sid, n), np.nan) for sid, n in zip(out.scenario_id, out.node_id)]
        out["last_obs_alert"] = [last_a.get((sid, n), np.nan) for sid, n in zip(out.scenario_id, out.node_id)]
        return out
