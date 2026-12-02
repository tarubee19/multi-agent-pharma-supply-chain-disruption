"""
As-of-time availability mechanism for PharmaNet-Disrupt v2.

Rule: a record may inform a prediction made on day t only if  observation_time <= t.
Hidden truth (table node_health; columns true_*, label_*, v2_pathway, decision_day) is never readable here.

    snap = snapshot(signals, alerts, nodes_v2, t)          # one DataFrame row per supply node, as of day t
    X    = asof_series(signals_of_one_entity, "otif_rate", T)  # daily step function, value known on each day

Normalisation uses only each entity's own past observations (expanding mean / std up to t), never the full series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HIDDEN_TABLES = {"node_health", "node_daily", "api_daily"}
HIDDEN_PREFIXES = ("true_", "label_")
HIDDEN_COLUMNS = {"v2_pathway", "decision_day", "is_false_alarm", "true_event_id", "true_is_false_alarm"}
SIGNAL_COLS = ["scenario_id", "entity", "entity_type", "family", "signal", "event_time", "publication_time",
               "ingestion_time", "observation_time", "value"]
ALERT_COLS = ["scenario_id", "alert_id", "source", "family", "entity_type", "entity", "entity_text", "reported_category",
              "status", "text", "event_time", "publication_time", "ingestion_time", "observation_time", "forecast_prob",
              "duplicate_of"]
LEADING_CATS = ["inspection_findings", "warning_letter", "corrective_action", "quality_deviation", "financial_distress",
                "discontinuation_notice", "planned_shutdown", "allocation"]


def is_hidden(col: str) -> bool:
    return col.startswith(HIDDEN_PREFIXES) or col in HIDDEN_COLUMNS


def observable(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Return only the observable columns of a signals / alerts table (raises if a required column is missing)."""
    cols = SIGNAL_COLS if kind == "signals" else ALERT_COLS
    out = df[[c for c in cols if c in df.columns]]
    assert not any(is_hidden(c) for c in out.columns)
    return out


def available(df: pd.DataFrame, t: int) -> pd.DataFrame:
    return df[df.observation_time <= t]


def asof_series(rows: pd.DataFrame, T: int):
    """rows: observations of ONE (entity, signal). Returns (value[T], age[T]) where value[t] is the latest value with
    observation_time <= t (NaN before the first), age[t] = t - event_time of that record. Ties: later publication wins."""
    r = rows.sort_values(["observation_time", "publication_time"], kind="stable")
    ot = r.observation_time.to_numpy(); v = r.value.to_numpy(np.float64); et = r.event_time.to_numpy()
    days = np.arange(T)
    k = np.searchsorted(ot, days, side="right") - 1
    val = np.where(k >= 0, v[np.maximum(k, 0)], np.nan)
    age = np.where(k >= 0, days - et[np.maximum(k, 0)], np.nan)
    return val, age


def expanding_z(val: np.ndarray, min_n: int = 4):
    """z-score of a daily step series against its own PAST distinct observations only (causal)."""
    out = np.full_like(val, np.nan)
    seen = []
    last = None
    for t, x in enumerate(val):
        if x == x and (last is None or x != last):
            seen.append(x); last = x
        if len(seen) >= min_n and x == x:
            past = np.array(seen[:-1]) if len(seen) > 1 else np.array(seen)
            sd = past.std() if past.std() > 1e-9 else 1.0
            out[t] = (x - past.mean()) / sd
    return out


def snapshot(signals: pd.DataFrame, alerts: pd.DataFrame, nodes_v2: pd.DataFrame, t: int) -> pd.DataFrame:
    """Valid as-of snapshot for every supply node of the scenario(s) given, using only records observed by day t."""
    S = available(observable(signals, "signals"), t)
    A = available(observable(alerts, "alerts"), t)
    rows = []
    for nd in nodes_v2.itertuples():
        r = dict(scenario_id=nd.scenario_id, node_id=nd.node_id, t=t)
        mine = S[(S.scenario_id == nd.scenario_id) & (S.entity == nd.node_id)]
        for name, g in mine.groupby("signal"):
            g = g.sort_values("observation_time")
            r[f"last_{name}"] = g.value.iloc[-1]
            r[f"age_{name}"] = t - g.event_time.iloc[-1]
            past = g.value.iloc[:-1]
            r[f"z_{name}"] = (g.value.iloc[-1] - past.mean()) / (past.std() if len(past) > 2 and past.std() > 0 else 1.0) if len(past) >= 3 else np.nan
        reg = S[(S.scenario_id == nd.scenario_id) & (S.entity == f"REGION-{nd.region}")]
        if len(reg):
            r["last_trade_risk_index"] = reg.sort_values("observation_time").value.iloc[-1]
        a = A[(A.scenario_id == nd.scenario_id) & (A.entity == nd.node_id) & (A.duplicate_of.isna())]
        for cat in LEADING_CATS:
            r[f"n90_{cat}"] = int(((a.reported_category == cat) & (a.observation_time > t - 90)).sum())
        r["n30_unverified"] = int(((a.source == "unverified report") & (a.observation_time > t - 30)).sum())
        # open external forecasts that refer to a future date and have not been cancelled
        ext = A[(A.scenario_id == nd.scenario_id) & (((A.entity_type == "region") & (A.entity == nd.region)) |
                                                      ((A.entity_type == "corridor") & (A.entity == nd.corridor)))]
        for cat, key in (("storm_forecast", "storm"), ("port_congestion_forecast", "port")):
            f = ext[(ext.reported_category == cat) & (ext.event_time >= t)]
            p = 0.0
            for _, g in f.groupby("event_time"):
                last = g.sort_values("observation_time").iloc[-1]
                p = max(p, float(last.forecast_prob or 0.0) if last.status != "cancelled" else 0.0)
            r[f"open_{key}_prob"] = p
        rows.append(r)
    out = pd.DataFrame(rows)
    assert not any(is_hidden(c) for c in out.columns)
    return out
