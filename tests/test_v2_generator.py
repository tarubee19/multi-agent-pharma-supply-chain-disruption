"""Phase 2 tests: timestamps, as-of availability, hidden-field exclusion, determinism, v1 untouched."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.sim import generate as g1, pharmasim as ps  # noqa: E402
from mapsc.sim2.asof import asof_series, expanding_z, is_hidden, snapshot  # noqa: E402
from mapsc.sim2.generate_v2 import build_one  # noqa: E402


@pytest.fixture(scope="module")
def scen():
    return [build_one("test", "iid", i, {}) for i in range(3)]


def frames(r):
    return pd.DataFrame(r["signals"]), pd.DataFrame(r["alerts_v2"]), pd.DataFrame(r["nodes_v2"]), pd.DataFrame(r["events"])


def test_timestamp_order(scen):
    for r in scen:
        s, a, _, _ = frames(r)
        for df in (s, a):
            assert (df.publication_time <= df.ingestion_time).all()
            assert (df.ingestion_time <= df.observation_time).all()
        assert (s.publication_time >= s.event_time).all()        # measurements are published after the period


def test_post_onset_reports_never_precede_onset(scen):
    for r in scen:
        _, a, _, ev = frames(r)
        rep = a[(a.family == "event_report") & a.true_event_id.notna()].merge(
            ev[["event_id", "start_day"]], left_on="true_event_id", right_on="event_id")
        assert (rep.publication_time >= rep.start_day).all()


def test_event_time_not_leaked_into_observables(scen):
    for r in scen:
        s, a, n, _ = frames(r)
        assert not any(is_hidden(c) for c in s.columns)
        assert set(n.columns) == {"scenario_id", "node_id", "tier", "region", "parent_id", "corridor", "n_links"}


def test_snapshot_uses_only_observed_records(scen):
    s, a, n, _ = frames(scen[0])
    t = 300
    base = snapshot(s, a, n, t)
    # perturb everything observed after t: the snapshot must not change
    s2 = s.copy(); a2 = a.copy()
    s2.loc[s2.observation_time > t, "value"] = 1e6
    a2.loc[a2.observation_time > t, "reported_category"] = "warning_letter"
    a2.loc[a2.observation_time > t, "forecast_prob"] = 0.99
    pd.testing.assert_frame_equal(base, snapshot(s2, a2, n, t))
    assert not any(is_hidden(c) for c in base.columns)


def test_snapshot_rejects_hidden_columns(scen):
    s, a, n, _ = frames(scen[0])
    a = a.assign(true_hint=1)
    out = snapshot(s, a, n, 200)
    assert "true_hint" not in out.columns and "true_event_id" not in out.columns


def test_asof_series_and_causal_z():
    rows = pd.DataFrame(dict(observation_time=[5, 10, 20], publication_time=[5, 10, 20], event_time=[3, 8, 18], value=[1.0, 2.0, 3.0]))
    v, age = asof_series(rows, 25)
    assert np.isnan(v[4]) and v[5] == 1 and v[9] == 1 and v[10] == 2 and v[24] == 3 and age[12] == 4
    z = expanding_z(np.array([1, 1, 2, 3, 4, 100.0]), min_n=4)
    z2 = expanding_z(np.array([1, 1, 2, 3, 4, -5.0]), min_n=4)
    assert z[4] == z2[4]                                       # future value does not change today's z


def test_deterministic_and_seed_dependent():
    a = build_one("val", "iid", 7, {}); b = build_one("val", "iid", 7, {}); c = build_one("val", "iid", 8, {})
    pd.testing.assert_frame_equal(pd.DataFrame(a["signals"]), pd.DataFrame(b["signals"]))
    pd.testing.assert_frame_equal(pd.DataFrame(a["alerts_v2"]), pd.DataFrame(b["alerts_v2"]))
    assert [e["start_day"] for e in a["events"]] == [e["start_day"] for e in b["events"]]
    assert pd.DataFrame(a["signals"]).value.sum() != pd.DataFrame(c["signals"]).value.sum()


def test_same_network_as_v1():
    r = build_one("test", "iid", 0, {})
    sc = ps.sample_scenario(g1.scenario_seed("test", 0), "iid")
    assert [l["link_id"] for l in r["links"]] == [L["link_id"] for L in sc["links"]]
    v1_planned = sorted(e["start"] for e in sc["events"] if e["type"] == "planned_maintenance")
    assert sorted(e["start_day"] for e in r["events"] if e["event_type"] == "planned_maintenance") == v1_planned
