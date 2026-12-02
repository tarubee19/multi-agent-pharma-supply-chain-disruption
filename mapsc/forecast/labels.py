"""
Phase 1 - supplier/site-level FUTURE disruption labels (v2 forecasting task).

Unit of prediction: a supply node i (manufacturer site or API supplier) on prediction day t.
Target:  y_H(i, t) = 1  iff  the next disruption episode at node i starts in (t, t + H],
         estimated as P(T_i <= t + H | I_t, T_i > t), for H in HORIZONS.

Definitions (all explicit, all tested in tests/test_labels.py):

* Disruption events: supply-category events of the types in DISRUPTION_TYPES whose hit_nodes contain i.
  planned_maintenance and demand_surge are NOT disruptions (they are confounders).
* Active interval of an event: [start_day, end_day) ; end_day missing (permanent / censored) -> active to T.
* Overlap: active intervals at a node are merged into EPISODES. Only the first day of an episode is an onset.
  An event that starts while another is already active at the same node is part of the ongoing episode,
  not a new onset. Two episodes separated by >= 1 inactive day are separate onsets (so a new disruption during
  the capacity-recovery tail of an earlier one IS a new onset - it is not active any more).
* Left censoring: an episode active on day 0 (started in burn-in or on day 0) has no observable onset; it is
  excluded from the onset set and the node is simply "active" while it lasts.
* Eligibility (risk set): (i, t) is eligible for advance prediction only if NO episode is active at t.
  Already-started disruptions are therefore never counted as successful advance prediction.
* Right censoring: if no onset is observed in (t, T-1] and t + H > T - 1, the label is unknown -> masked out.
  An onset observed inside the horizon is a positive even near the end.
* Ongoing-event detection is a separate benchmark: y_now(i,t) = episode active at t, with days_since_onset.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

T = 730
HORIZONS = (7, 14, 30, 60)
DISRUPTION_TYPES = ("quality_failure", "regulatory_action", "api_shortage", "natural_disaster",
                    "logistics_disruption", "discontinuation")


def node_episodes(events: pd.DataFrame, node_ids, T: int = T):
    """events: events table of ONE scenario. Returns dict node -> (active bool[T], onsets list[int], onset_event_types)."""
    ev = events[events.event_type.isin(DISRUPTION_TYPES) & (events.start_day < T)]
    out = {}
    for n in node_ids:
        active = np.zeros(T, bool)
        starts = {}
        for e in ev.itertuples():
            if n not in json.loads(e.hit_nodes):
                continue
            s = int(e.start_day)
            end = T if (e.end_day is None or e.end_day != e.end_day) else int(min(e.end_day, T))
            end = max(end, s + 1)                       # at least one active day
            active[s:end] = True
            starts.setdefault(s, []).append(e.event_type)
        # onsets = first day of each merged run, excluding a run active on day 0 (left-censored)
        prev = np.concatenate([[False], active[:-1]])
        onsets = [int(d) for d in np.where(active & ~prev)[0] if d > 0]
        # type of the episode = types of events starting on its onset day
        types = [starts.get(d, ["unknown"])[0] for d in onsets]
        out[n] = (active, onsets, types)
    return out


def future_onset_labels(active: np.ndarray, onsets, horizons=HORIZONS):
    """For one node. Returns dict with
       eligible[T]          : no episode active at t (risk set)
       y[H][T] (int8)       : 1 onset in (t,t+H], 0 none, -1 censored / ineligible
       days_to_onset[T]     : days until the next onset (-1 if none observed)
       ongoing[T], days_since_onset[T] (for the separate detection benchmark)"""
    n = len(active)
    nxt = np.full(n, -1, np.int64)
    k = -1
    on = np.zeros(n, bool); on[list(onsets)] = True
    for t in range(n - 1, -1, -1):
        nxt[t] = k
        if on[t]:
            k = t
    # nxt[t] = first onset strictly after t
    dto = np.where(nxt >= 0, nxt - np.arange(n), -1)
    eligible = ~active
    y = {}
    for H in horizons:
        lab = np.full(n, -1, np.int8)
        pos = (dto > 0) & (dto <= H)
        known_neg = ~pos & (np.arange(n) + H <= n - 1)
        lab[pos] = 1
        lab[known_neg] = 0
        lab[~eligible] = -1
        y[H] = lab
    # ongoing detection labels
    since = np.full(n, -1, np.int64)
    last = -1
    for t in range(n):
        if on[t]:
            last = t
        if active[t] and last >= 0:                 # onsets only occur at run starts, so `last` is this run's onset
            since[t] = t - last
    return dict(eligible=eligible, y=y, days_to_onset=dto, ongoing=active.copy(), days_since_onset=since)


def build_node_labels(root: str, split: str, horizons=HORIZONS) -> dict:
    """All supply nodes of a split -> arrays (G,T) + meta. Hidden-truth derived; never pass to an agent as input."""
    ev = pd.read_parquet(f"{root}/{split}/events.parquet")
    nodes = pd.read_parquet(f"{root}/{split}/nodes.parquet")
    nodes = nodes.sort_values(["scenario_id", "node_id"]).reset_index(drop=True)
    evs = {s: d for s, d in ev.groupby("scenario_id")}
    G = len(nodes)
    Y = {H: np.full((G, T), -1, np.int8) for H in horizons}
    elig = np.zeros((G, T), bool); ongoing = np.zeros((G, T), bool)
    dto = np.full((G, T), -1, np.int16); since = np.full((G, T), -1, np.int16)
    onset_rows = []
    empty = ev.iloc[:0]
    for sid, nd in nodes.groupby("scenario_id", sort=False):
        eps = node_episodes(evs.get(sid, empty), nd.node_id.tolist())
        for g, nid in zip(nd.index, nd.node_id):
            active, onsets, types = eps[nid]
            r = future_onset_labels(active, onsets, horizons)
            for H in horizons:
                Y[H][g] = r["y"][H]
            elig[g] = r["eligible"]; ongoing[g] = r["ongoing"]
            dto[g] = r["days_to_onset"]; since[g] = r["days_since_onset"]
            onset_rows += [dict(scenario_id=sid, node_id=nid, g=g, onset_day=d, event_type=ty) for d, ty in zip(onsets, types)]
    return dict(meta=nodes, y=Y, eligible=elig, ongoing=ongoing, days_to_onset=dto, days_since_onset=since,
                onsets=pd.DataFrame(onset_rows), horizons=tuple(horizons))


def embargo_mask(T: int, H: int, cut: int, side: str):
    """Chronological split inside a network with an embargo so no outcome window crosses `cut`.
    side='before': prediction days t with t + H < cut ; side='after': t >= cut."""
    t = np.arange(T)
    return (t + H < cut) if side == "before" else (t >= cut)
