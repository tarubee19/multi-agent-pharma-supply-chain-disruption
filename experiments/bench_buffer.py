"""Spend-matched non-predictive buffer control on val (spec §18.8). val only.

    python experiments/bench_buffer.py --workers 3 --budget 480      # repeat until it prints "done"

Calibration reads and prints spend only; unmet units are written to the cache but never shown here.
Outputs: results/benchmark/recovery_buffer_rows.csv, recovery_buffer_calibration.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(EXP), EXP]

import bench_recovery as B  # noqa: E402
from mapsc.benchmarks import data as D  # noqa: E402

VARIANTS = ("buffer_uniform", "buffer_critical")
TARGET_ARM, TOL, MAX_PROBES = "mapsc_prep_high_risk", 0.005, 6
CASES = [(i, t0) for i in range(30, 60) for t0 in B.T0S]


def next_k(points, target):
    """points: [(k, spend)] including k = 1. Interpolate inside a bracket, else secant; spend only."""
    if len(points) == 1:
        return 1.2
    below = [p for p in points if p[1] < target]
    above = [p for p in points if p[1] > target]
    if below and above:
        (k0, s0), (k1, s1) = max(below), min(above)
    else:
        (k0, s0), (k1, s1) = sorted(points)[-2:]
    k = k0 + (target - s0) * (k1 - k0) / (s1 - s0) if s1 != s0 else 3.0
    return round(min(max(k, 1.0), 3.0), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget", type=int, default=0)
    a = ap.parse_args()
    started = time.time()
    closed = pd.read_csv(os.path.join(D.OUT, "recovery_closed_rows.csv"))
    spend = closed.groupby("policy").economic_cost.mean()
    target, base = float(spend[TARGET_ARM]), float(spend["recovery_lp"])
    result, rows = {}, []
    for name in VARIANTS:
        points, probes = [(1.0, base)], []
        while True:
            matched = [p for p in probes if abs(p["spend"] - target) <= TOL * target]
            k = next_k(points, target)
            stuck = any(abs(k - p["k"]) < 1e-9 for p in probes)             # k = 3 already tried, or no further step
            if matched or stuck or len(probes) >= MAX_PROBES:
                break
            left = a.budget - (time.time() - started) if a.budget else 0
            if a.budget and left <= 0:
                print(name, "paused", flush=True)
                return
            store = os.path.join(D.CACHE, f"{name}_k{k:.3f}.jsonl")
            jobs = [(i, t0, name, dict(k=k)) for i, t0 in CASES]
            done = B.run_resumable(jobs, a.workers, int(max(left, 1)) if a.budget else 0, store)
            if done is None:
                print(name, "k =", k, "paused", flush=True)
                return
            s = float(pd.DataFrame(done).economic_cost.mean())
            probes.append(dict(k=k, spend=s, store=os.path.basename(store)))
            points.append((k, s))
            print(f"{name} k={k} spend={s:,.0f} target={target:,.0f} ({s / target - 1:+.2%})", flush=True)
        best = matched[0] if matched else min(probes, key=lambda p: abs(p["spend"] - target))
        result[name] = dict(k=best["k"], spend=best["spend"], matched=bool(matched), relative_gap=best["spend"] / target - 1,
                            probes=[{x: p[x] for x in ("k", "spend")} for p in probes])
        with open(os.path.join(D.CACHE, best["store"])) as f:
            rows += [json.loads(line) for line in f]
    pd.DataFrame(rows).sort_values(["policy", "i", "t0"]).to_csv(os.path.join(D.OUT, "recovery_buffer_rows.csv"), index=False)
    json.dump(dict(target_arm=TARGET_ARM, target_spend=target, tolerance=TOL, cases="val 30-59 x t0 {180, 450}",
                   controls=result), open(os.path.join(D.OUT, "recovery_buffer_calibration.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
