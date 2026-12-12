"""Final `test` closed-loop recovery evaluation (spec §18.9): 26 weeks, test 30-59 x t0 {180, 450}.

Frozen from val: (s,S) = recovery_ss_tuning.json; buffer floors k = 1.147 (uniform) and 1.170 (critical-only),
recovery_buffer_calibration.json. Post-hoc diagnostic: the uniform floor re-matched on `test` spend to the
`mapsc_prep_all` mean economic_cost (spend only is read while calibrating, §18.8 rule, tolerance 0.5 %).
Resumable; repeat until it prints "done".

    BENCH_UNLOCK_TEST=final-2026-12-12 BENCH_SPLIT=test python experiments/bench_final_recovery.py --workers 3 --budget 480
Output: results/benchmark/test_recovery_closed_rows.csv, test_recovery_buffer_calibration.json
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
from bench_buffer import MAX_PROBES, TOL, next_k  # noqa: E402
from mapsc.benchmarks import data as D  # noqa: E402

assert D.SPLIT == "test" and D.UNLOCK_TEST
CASES = [(i, t0) for i in range(30, 60) for t0 in B.T0S]
MAIN = ("default_buyer", "recovery_lp", "mapsc_prep_all", "sS_dual", "myopic_lp", "perfect_info_reference")
FROZEN_CAL = json.load(open(os.path.join(D.OUT, "recovery_buffer_calibration.json")))["controls"]
SS = json.load(open(os.path.join(D.OUT, "recovery_ss_tuning.json")))["selected"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget", type=int, default=0)
    a = ap.parse_args()
    started = time.time()

    def left():
        return max(a.budget - (time.time() - started), 1) if a.budget else 0

    def run(jobs, store):
        if a.budget and time.time() - started > a.budget:
            return None
        return B.run_resumable(jobs, a.workers, int(left()), store)

    ku, kc = FROZEN_CAL["buffer_uniform"]["k"], FROZEN_CAL["buffer_critical"]["k"]
    groups = [("main", [(i, t0, p, SS if p == "sS_dual" else None) for i, t0 in CASES for p in MAIN]),
              ("buffer_uniform", [(i, t0, "buffer_uniform", dict(k=ku)) for i, t0 in CASES]),
              ("buffer_critical", [(i, t0, "buffer_critical", dict(k=kc)) for i, t0 in CASES])]
    rows = {}
    for name, jobs in groups:
        r = run(jobs, os.path.join(D.CACHE, f"closed_{name}.jsonl"))
        if r is None:
            print(name, "paused", flush=True)
            return
        rows[name] = r
    main_df = pd.DataFrame(rows["main"])
    target = float(main_df[main_df.policy == "mapsc_prep_all"].economic_cost.mean())
    base = float(main_df[main_df.policy == "recovery_lp"].economic_cost.mean())
    points, probes = [(1.0, base)], []
    while True:                                             # post-hoc spend-matched uniform floor; spend only is read
        matched = [p for p in probes if abs(p["spend"] - target) <= TOL * target]
        k = next_k(points, target)
        if matched or any(abs(k - p["k"]) < 1e-9 for p in probes) or len(probes) >= MAX_PROBES:
            break
        r = run([(i, t0, "buffer_uniform", dict(k=k)) for i, t0 in CASES], os.path.join(D.CACHE, f"matched_k{k:.3f}.jsonl"))
        if r is None:
            print("matched k =", k, "paused", flush=True)
            return
        s = float(pd.DataFrame(r).economic_cost.mean())
        probes.append(dict(k=k, spend=s))
        points.append((k, s))
        print(f"matched k={k} spend={s:,.0f} target={target:,.0f} ({s / target - 1:+.2%})", flush=True)
    best = matched[0] if matched else min(probes, key=lambda p: abs(p["spend"] - target))
    with open(os.path.join(D.CACHE, f"matched_k{best['k']:.3f}.jsonl")) as f:
        mrows = [dict(json.loads(l), policy="buffer_uniform_matched") for l in f]
    allr = pd.DataFrame(rows["main"] + rows["buffer_uniform"] + rows["buffer_critical"] + mrows)
    allr.sort_values(["policy", "i", "t0"]).to_csv(os.path.join(D.OUT, "test_recovery_closed_rows.csv"), index=False)
    json.dump(dict(target_arm="mapsc_prep_all", target_spend=target, tolerance=TOL, post_hoc=True,
                   frozen_from_val=dict(buffer_uniform=ku, buffer_critical=kc, sS=SS),
                   matched=dict(k=best["k"], spend=best["spend"], relative_gap=best["spend"] / target - 1, matched=bool(matched),
                                probes=probes)),
              open(os.path.join(D.OUT, "test_recovery_buffer_calibration.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
