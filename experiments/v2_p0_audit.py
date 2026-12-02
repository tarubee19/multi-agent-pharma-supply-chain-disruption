"""
v2 / Phase 0-1 audit: measure (not assume) whether the v1 pipeline predicts supplier disruptions BEFORE onset,
and where information that is unavailable at prediction time can enter.
Writes results/v2/audit.json. Reads v1 caches/results; changes nothing in v1.
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.agents.early_warning import link_target  # noqa: E402
from mapsc.forecast.labels import DISRUPTION_TYPES, HORIZONS, build_node_labels  # noqa: E402

ROOT = "data"
OUT = "results/v2"
os.makedirs(OUT, exist_ok=True)
rep = {}

# ---------------------------------------------------------------- A. what the v1 link target actually contains
d = pickle.load(open("cache/test.pkl", "rb"))
L = d["link"]
y14 = link_target(L, 14); now = L["y_dis"]
pos = y14.sum()
rep["v1_link_target"] = dict(
    definition="disrupted now OR within 14 days (link level)",
    positive_link_days=int(pos),
    share_of_positives_already_disrupted=float((y14 & now).sum() / pos),
    share_of_positives_future_onset_only=float((y14 & ~now).sum() / pos))

# v1 agent alarms relative to onset (thresholds from v1 val, 5% FA)
s = np.load("results/exp1_test_scores.npz")["link_risk"]
thr = json.load(open("results/exp1_early_warning.json"))["thresholds"]["link"]["agent1_signals+alerts"]
alarm = s >= thr
meta = L["meta"]; key = {(a, b): i for i, (a, b) in enumerate(zip(meta.scenario_id, meta.link_id))}
before, after, never = 0, 0, 0
for e in d["events"].itertuples():
    if e.start_day < 30:
        continue
    idx = [key[(e.scenario_id, l)] for l in json.loads(e.affected_links) if (e.scenario_id, l) in key]
    if not idx:
        continue
    pre = alarm[idx, e.start_day - 14:e.start_day].any()
    post = alarm[idx, e.start_day:e.start_day + 60].any()
    before += pre; after += (post and not pre); never += (not pre and not post)
n = before + after + never
rep["v1_agent1_alarm_timing_test"] = dict(events=int(n), first_alarm_in_14d_before_onset=before / n,
                                          first_alarm_after_onset=after / n, no_alarm_within_60d=never / n,
                                          note="pre-onset alarms on a link may still be caused by an earlier ongoing event")
del d, L, s, alarm

# ---------------------------------------------------------------- B. alert timing relative to the true onset
ev = pd.read_parquet(f"{ROOT}/train/events.parquet")
al = pd.read_parquet(f"{ROOT}/train/alerts.parquet")
m = al.dropna(subset=["true_event_id"]).merge(ev[["scenario_id", "event_id", "event_type", "start_day"]],
                                               left_on=["scenario_id", "true_event_id"], right_on=["scenario_id", "event_id"])
m["lag"] = m.day - m.start_day
rep["alert_timing_by_type_train"] = {
    t: dict(n=int(len(g)), share_published_before_onset=float((g.lag < 0).mean()),
            share_at_or_after_onset=float((g.lag >= 0).mean()), median_lag_days=float(g.lag.median()))
    for t, g in m.groupby("event_type")}
rep["alert_sources_without_event_link"] = al[al.true_event_id.isna()].source.value_counts().to_dict()
rep["alert_timestamps"] = "single `day` column only: no separate publication vs ingestion timestamp"

# ---------------------------------------------------------------- C. allocation notices: centred window + full-horizon mean
import glob  # noqa: E402
f = sorted(glob.glob(f"{ROOT}/train/link_daily/*.parquet"))[0]
ld = pd.read_parquet(f, columns=["scenario_id", "link_id", "day", "true_backlog", "true_orders"])
alloc = al[al.source == "supplier allocation notice"]
lk = pd.read_parquet(f"{ROOT}/train/links.parquet")
early, tot = 0, 0
for (sid, lid), g in ld.groupby(["scenario_id", "link_id"]):
    g = g.sort_values("day")
    ratio = g.true_backlog.to_numpy() / max(g.true_orders.mean(), 1e-9)   # generator normalises by the FULL-horizon mean
    causal = np.cumsum(ratio > 21)
    mfr = lk[(lk.scenario_id == sid) & (lk.link_id == lid)].manufacturer.iloc[0]
    for day in alloc[(alloc.scenario_id == sid) & (alloc.entity == mfr)].day:
        tot += 1
        early += causal[day] == 0      # notice issued before the condition had been true on any day so far
rep["allocation_notice_check_one_shard"] = dict(
    notices=int(tot), issued_before_condition_first_true=int(early),
    issues=["centred 14-day convolution (mode='same') looks up to 7 days ahead",
            "backlog normalised by the full-horizon mean of orders (future information)"])

# ---------------------------------------------------------------- D. feature-level leakage in v1 features.py
rep["v1_feature_leakage"] = [
    dict(feature="c_hat (and w_c_hat)", issue="normalised by share.mean over all 730 days -> uses future sourcing shares",
         severity="mild; fix: expanding (past-only) mean"),
    dict(feature="alerts30 / alerts_off30", issue="alerts are almost all published at/after onset (see B): they are "
         "concurrent/lagging indicators, valid for detection, not evidence of advance prediction"),
    dict(feature="link y target", issue="mixes ongoing (already started) and future events; event metric is delay AFTER onset"),
]

# ---------------------------------------------------------------- E. Phase-1 label statistics
stats = {}
for sp in ["train", "val", "test", "test_ood_severe", "test_ood_network", "test_ood_noise"]:
    lab = build_node_labels(ROOT, sp)
    on = lab["onsets"]
    st = dict(nodes=int(len(lab["meta"])), onsets=int(len(on)),
              onsets_by_type=on.event_type.value_counts().to_dict() if len(on) else {},
              share_node_days_ongoing=float(lab["ongoing"].mean()))
    for H in HORIZONS:
        y = lab["y"][H]
        st[f"H{H}"] = dict(eligible_labelled=int((y >= 0).sum()), positives=int((y == 1).sum()),
                           base_rate=float((y == 1).sum() / max((y >= 0).sum(), 1)),
                           censored_or_ineligible=float((y < 0).mean()))
    stats[sp] = st
    print(sp, st["onsets"], {H: round(st[f"H{H}"]["base_rate"], 4) for H in HORIZONS}, flush=True)
    if sp in ("train", "val", "test"):
        np.savez_compressed(f"cache/v2_labels_{sp}.npz", **{f"y{H}": lab["y"][H] for H in HORIZONS},
                            ongoing=lab["ongoing"], dto=lab["days_to_onset"], since=lab["days_since_onset"])
        lab["meta"].to_parquet(f"cache/v2_labels_{sp}_meta.parquet"); on.to_parquet(f"cache/v2_onsets_{sp}.parquet")
# overlap / left-censoring counts on train
ev_s = ev[ev.event_type.isin(DISRUPTION_TYPES)]
stats["train_overlap_note"] = dict(disruption_events=int(len(ev_s)), node_onsets=stats["train"]["onsets"],
                                   explanation="node onsets differ from events: region events hit several nodes; "
                                               "overlapping events at one node merge into one episode")
rep["phase1_label_stats"] = stats
json.dump(rep, open(f"{OUT}/audit.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in rep.items() if k != "phase1_label_stats"}, indent=1, default=float))
