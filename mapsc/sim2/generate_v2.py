"""
Build PharmaNet-Disrupt v2 (separately versioned; v1 code and data are untouched).

    python -m mapsc.sim2.generate_v2 --out data_v2 --scale full      # ~3,600 scenarios
    python -m mapsc.sim2.generate_v2 --out /tmp/s --scale sample     # small

Per scenario:
  1. v1 network + v1 planned maintenance / demand surges   (v1 sampler, v1 seed -> identical networks to v1)
  2. v2 hidden health process and hazard-driven supply onsets (health.py, v2 seed)
  3. v1 physics simulation of the resulting event list      (pharmasim.simulate, unchanged)
  4. v1 tables / labels (generate.build, unchanged), v1 alerts dropped
  5. v2 tables: signals, alerts_v2 (4 timestamps), node_health (hidden), nodes_v2, dependencies
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ..sim import generate as g1
from ..sim import pharmasim as ps
from .health import BETA_A, BETA_D, BETA_Q, RATE_CAL, sample_v2, v2_seed
from .signals import make_v2_tables

# split -> (v1 regime, n, v2 observation knobs)
SPLITS = {
    "full": {"train": ("iid", 2000, {}), "val": ("iid", 400, {}), "test": ("iid", 400, {}),
             "test_ood_severe": ("ood_severe", 200, {}), "test_ood_network": ("ood_network", 200, {}),
             "test_ood_noise": ("ood_noise", 200, dict(noise=2.0, missing=2.0)),
             "test_ood_signal": ("iid", 200, dict(noise=1.5, delay=1.75, missing=2.0))},
    "sample": {"train": ("iid", 12, {}), "val": ("iid", 4, {}), "test": ("iid", 4, {}),
               "test_ood_severe": ("ood_severe", 3, {}), "test_ood_network": ("ood_network", 3, {}),
               "test_ood_noise": ("ood_noise", 3, dict(noise=2.0, missing=2.0)),
               "test_ood_signal": ("iid", 3, dict(noise=1.5, delay=1.75, missing=2.0))},
}
SHARD = 100
DAILY = ["link_daily", "product_daily", "node_daily", "api_daily", "node_health"]
STATIC = ["scenarios", "nodes", "products", "links", "mfr_molecule", "events", "shortages",
          "nodes_v2", "dependencies", "signals", "alerts_v2"]


def build_one(split, regime, i, knobs):
    sc = ps.sample_scenario(g1.scenario_seed(split, i), regime)          # v1 seed: same network as v1
    sc2, truth = sample_v2(sc, v2_seed(split, i), knobs)
    out = ps.simulate(sc2)
    res = g1.build(sc2, out, split, i)
    res.pop("alerts")                                                     # v1 alerts replaced by alerts_v2
    for r, e in zip(sorted(res["events"], key=lambda r: r["event_id"]), sorted(sc2["events"], key=lambda e: e["event_id"])):
        r["v2_pathway"] = e.get("v2_pathway"); r["decision_day"] = e.get("decision_day")
    sid = f"{split}-{i:05d}"
    unmet = out["product"]["unmet"]; dem = out["product"]["demand"]
    short = unmet > 0.02 * np.maximum(dem, 1e-9)
    rng = np.random.default_rng(v2_seed(split, i) + 31337)
    extra = make_v2_tables(sid, sc2, out, truth, res["events"], short, rng, knobs)
    res["node_health"] = extra["node_health"]
    for k in ("signals", "alerts_v2"):
        res[k] = extra[k].to_dict("records")
    res["nodes_v2"] = extra["nodes_v2"]; res["dependencies"] = extra["dependencies"]
    return res


def _job(a):
    return build_one(*a)


def write_split(out_dir, split, regime, n, knobs, workers):
    d = os.path.join(out_dir, split); os.makedirs(d, exist_ok=True)
    jobs = [(split, regime, i, knobs) for i in range(n)]
    static = {k: [] for k in STATIC}
    with Pool(workers) as pool:
        for s0 in range(0, n, SHARD):
            res = pool.map(_job, jobs[s0:s0 + SHARD])
            shard = s0 // SHARD
            for tab in DAILY:
                df = pd.concat([r[tab] for r in res], ignore_index=True)
                os.makedirs(os.path.join(d, tab), exist_ok=True)
                df.to_parquet(os.path.join(d, tab, f"part-{shard:04d}.parquet"), compression="zstd", index=False)
            for k in static:
                for r in res:
                    static[k].extend(r[k])
            print(f"  {split}: {min(s0 + SHARD, n)}/{n}", flush=True)
    for k, rows in static.items():
        pd.DataFrame(rows).to_parquet(os.path.join(d, f"{k}.parquet"), compression="zstd", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_v2")
    ap.add_argument("--scale", default="full", choices=list(SPLITS))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    t0 = time.time()
    for split, (regime, n, knobs) in SPLITS[a.scale].items():
        if a.only and split not in a.only.split(","):
            continue
        write_split(a.out, split, regime, n, knobs, a.workers)
    meta = dict(name="PharmaNet-Disrupt", version="2.0", base_version="1.0", horizon_days=ps.T_DAYS, burn_in_days=ps.BURN_IN,
                splits={k: dict(regime=v[0], n_scenarios=v[1], observation_knobs=v[2]) for k, v in SPLITS[a.scale].items()},
                hazard_coefficients=dict(quality=BETA_Q, api=BETA_A, discontinuation=BETA_D), rate_calibration=RATE_CAL,
                hidden=dict(tables=["node_health", "node_daily", "api_daily"], column_prefixes=["true_", "label_"],
                            columns=["v2_pathway", "decision_day", "is_false_alarm"]),
                generated_seconds=round(time.time() - t0, 1),
                software=dict(python=__import__("sys").version.split()[0], numpy=np.__version__, pandas=pd.__version__))
    json.dump(meta, open(os.path.join(a.out, "metadata.json"), "w"), indent=2)
    print("done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
