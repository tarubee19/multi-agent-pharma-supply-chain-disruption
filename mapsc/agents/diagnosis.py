"""
Agent 2 - PIML Diagnosis Agent (online use at decision time).

Given the affected supplier links and data up to t_d it estimates, per link:
  onset of the impact on receipts, severity (1 - capacity floor) with the PIML model fitted only on days <= t_d,
  and a duration DISTRIBUTION (quantiles) from training disruptions, conditioned on the cause reported in text alerts
  when one is available (alert reading = the Reader function of this agent).
Output: planning gap scenarios gap_k[product, week] with probabilities.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import piml
from ..planning import H_WEEKS

CAUSES = ["quality_failure", "regulatory_action", "api_shortage", "natural_disaster", "logistics_disruption", "discontinuation"]


class DiagnosisAgent:
    def __init__(self, train_events: pd.DataFrame, use_piml=True, quantiles=(0.25, 0.5, 0.75), probs=(0.25, 0.5, 0.25)):
        ev = train_events[(train_events.category == "supply") & train_events.in_horizon]
        dur = (ev.end_day.fillna(730) - ev.start_day).clip(lower=1)
        self.dur_q = {c: np.quantile(dur[ev.event_type == c], quantiles) for c in CAUSES if (ev.event_type == c).any()}
        self.dur_q["unknown"] = np.quantile(dur, quantiles)
        self.sev_prior = {c: float(ev.severity[ev.event_type == c].median()) for c in CAUSES if (ev.event_type == c).any()}
        self.sev_prior["unknown"] = float(ev.severity.median())
        self.use_piml, self.quantiles, self.probs = use_piml, quantiles, probs

    def read_alerts(self, obs):
        """Reader: most frequent supply cause reported in alerts about the disrupted sites / their API suppliers (last 60 d)."""
        ents = set(obs["disrupted_sites_obs"]) | {a for a in obs["link_api"].values() if a}
        a = obs["alerts"]
        a = a[(a.day >= obs["t_d"] - 60) & a.entity.isin(ents) & a.reported_cause.isin(CAUSES)]
        return a.reported_cause.value_counts().index[0] if len(a) else "unknown"

    def diagnose(self, inst, mode="prior"):
        o = inst.obs
        cause = self.read_alerts(o)
        q = self.dur_q.get(cause, self.dur_q["unknown"])
        sev = self.sev_prior.get(cause, self.sev_prior["unknown"])
        onset = o["t_d"]
        if mode == "piml" and o.get("est_sev") is not None:
            sev, onset = o["est_sev"], o.get("onset_est", o["t_d"])
        elif mode == "learned" and o.get("learned") is not None:
            sev, q = o["learned"]["severity"], o["learned"]["duration_q"]
        elif mode == "oracle":                                     # ANALYSIS ONLY: hidden truth
            tr = inst.truth; dur = (tr["end"] if tr["end"] == tr["end"] else 730) - tr["start"]
            sev, q, onset = o["true_sev"], [dur, dur, dur], tr["start"]
        scen = []
        for d in q:
            g = np.zeros((len(inst.products), H_WEEKS))
            for l in o["affected_links"]:
                p = inst.products.index(o["link_product"][l])
                a0 = onset + o["lag_est"][l] - o["w0"]                  # days relative to the window origin
                for w in range(H_WEEKS):
                    lo, hi = 7 * w, 7 * w + 7
                    overlap = max(0, min(hi, a0 + d) - max(lo, a0))
                    g[p, w] += o["v_link"][l] * sev * overlap
            g[:, : o["dec_days"] // 7] = 0.0                          # already absorbed by the stock observed at t_d
            scen.append(g)
        return dict(cause=cause, severity=float(sev), duration_q=[float(x) for x in q], gaps=scen, probs=list(self.probs))


def online_piml(link_series, t_d, nominal, lead, window=150):
    """Fit the PIML window model on [t_d-window, t_d] only. Returns (onset_day, severity) per link (np arrays).
    link_series: dict of (B, 730) arrays orders/receipts/outstanding."""
    B = len(nominal)
    lo = np.clip(np.asarray(t_d) - window, 0, 730 - window - 1)
    idx = lo[:, None] + np.arange(window + 1)[None, :]
    g = {k: np.take_along_axis(v, idx, 1) for k, v in link_series.items()}
    lam, r, R, b = piml.prepare(g["orders"], g["receipts"], g["outstanding"], nominal, lead)
    out = piml.fit(lam, r, R, b, np.full(B, window * 0.6), np.full(B, window + 30.0), restarts=(0.0,),
                   grid=list(range(30, window - 5, 30)), iters=150)
    seen = out["ts"] < window - 3                                  # impact already visible before t_d
    onset = np.where(seen, lo + out["ts"], np.nan)
    sev = np.where(seen, 1 - out["floor"], np.nan)
    return onset, sev


def diag_features(d, sid, affected_links, t_d, lookback=60):
    """Observable feature vector for the learned diagnosis head, from a feature cache `d` (features.build_split).
    Mean and max of the affected links' signals at t_d, the affected products' stock signals, and counts of alert
    causes about the affected sites / their API suppliers / regions in the last `lookback` days."""
    L, P = d["link"], d["prod"]; meta = L["meta"]
    rows = np.where((meta.scenario_id == sid).to_numpy() & meta.link_id.isin(affected_links).to_numpy())[0]
    if len(rows) == 0:
        return None
    sh = L["X"][rows, max(t_d - 30, 0), L["names"].index("share")]
    if sh.max() < 0.02:
        return None
    x = L["X"][rows, t_d]
    pmeta = P["meta"]
    prows = np.where((pmeta.scenario_id == sid).to_numpy() & pmeta.product_id.isin(meta.product_id.iloc[rows]).to_numpy())[0]
    xp = P["X"][prows, t_d]
    al = d["static"]["alerts"]
    ents = set(meta.manufacturer.iloc[rows]) | set(meta.api_supplier.iloc[rows]) | {f"REGION-{r}" for r in meta.mfr_region.iloc[rows]}
    a = al[(al.scenario_id == sid) & (al.day <= t_d) & (al.day > t_d - lookback) & al.entity.isin(ents)]
    cause = [float((a.reported_cause == c).sum()) for c in CAUSES] + [float((a.reported_cause == "unknown").sum()), float(len(a))]
    return np.concatenate([x.mean(0), x.max(0), xp.mean(0), cause,
                           [len(rows), meta.manufacturer.iloc[rows].nunique(), len(prows), t_d]]).astype(np.float32)
