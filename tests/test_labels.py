import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.forecast.labels import embargo_mask, future_onset_labels, node_episodes  # noqa: E402

T = 100


def ev(rows):
    return pd.DataFrame([dict(event_type=t, start_day=s, end_day=e, hit_nodes=json.dumps(n)) for t, s, e, n in rows])


def test_single_event_labels():
    eps = node_episodes(ev([("quality_failure", 50, 60, ["A"])]), ["A"], T=T)
    active, onsets, types = eps["A"]
    assert onsets == [50] and types == ["quality_failure"]
    r = future_onset_labels(active, onsets, (7, 14))
    y7 = r["y"][7]
    assert y7[43] == 1 and y7[49] == 1          # onset within (t, t+7]
    assert y7[42] == 0                          # 8 days ahead -> negative for H=7
    assert r["y"][14][42] == 1
    assert (y7[50:60] == -1).all()              # already started -> excluded, never a positive
    assert y7[60] == 0                          # after the end, eligible again
    assert r["ongoing"][50:60].all() and r["days_since_onset"][55] == 5


def test_overlap_merged_into_one_episode():
    e = ev([("api_shortage", 20, 40, ["A"]), ("quality_failure", 30, 50, ["A"])])
    active, onsets, _ = node_episodes(e, ["A"], T=T)["A"]
    assert onsets == [20]                       # event starting during an active episode is not a new onset
    assert active[20:50].all() and not active[50]


def test_new_disruption_after_end_is_new_onset():
    e = ev([("api_shortage", 20, 40, ["A"]), ("quality_failure", 45, 50, ["A"])])
    _, onsets, _ = node_episodes(e, ["A"], T=T)["A"]
    assert onsets == [20, 45]


def test_confounders_excluded_and_other_nodes_untouched():
    e = ev([("planned_maintenance", 10, 20, ["A"]), ("demand_surge", 10, 30, []), ("natural_disaster", 30, 35, ["A", "B"])])
    eps = node_episodes(e, ["A", "B", "C"], T=T)
    assert eps["A"][1] == [30] and eps["B"][1] == [30] and eps["C"][1] == []


def test_left_censored_episode_has_no_onset():
    active, onsets, _ = node_episodes(ev([("quality_failure", 0, 10, ["A"])]), ["A"], T=T)["A"]
    assert onsets == [] and active[:10].all()


def test_permanent_event_and_right_censoring():
    active, onsets, _ = node_episodes(ev([("discontinuation", 90, None, ["A"])]), ["A"], T=T)["A"]
    assert active[90:].all()
    r = future_onset_labels(active, onsets, (7, 30))
    assert r["y"][30][85] == 1                  # onset observed inside horizon -> positive even near the end
    no = future_onset_labels(np.zeros(T, bool), [], (30,))
    assert no["y"][30][69] == 0 and no["y"][30][70] == -1   # t+H beyond the horizon, no onset -> censored
    assert (no["y"][30][70:] == -1).all()


def test_embargo():
    m = embargo_mask(100, 14, 50, "before")
    assert m[35] and not m[36]
    assert embargo_mask(100, 14, 50, "after")[50] and not embargo_mask(100, 14, 50, "after")[49]
