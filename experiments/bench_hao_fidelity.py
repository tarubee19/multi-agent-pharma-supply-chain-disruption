"""Fidelity check of our Hao implementation on a re-implementation of the paper's own 4-tier simulator.

Parameters are chosen on selection seeds 1000-1029 and reported on seeds 0-99 (single-edge, alpha = 1, as Table I).
The paper's baseline (buyer inventory below the 5th percentile of its pre-disruption distribution) is run as published,
with the onset known, because that is the paper's own protocol.

    python experiments/bench_hao_fidelity.py
Output: results/benchmark/hao_fidelity.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.benchmarks import hao as H  # noqa: E402
from mapsc.benchmarks import hao_sim as HS  # noqa: E402

SERIES_GRID = [dict(L=L, m=m, rho=rho) for L, m, rho in itertools.product((10, 20, 30), (1, 3), (0.05, 0.15))]
GRAPH_GRID = [dict(eta=e, theta=th, persist=k) for e, th, k in itertools.product((0.7, 0.9), (0.1, 0.5), (1, 3))]


def trial(job):
    seed, series_cfg, graph_cfgs, alpha, overlap = job
    s = HS.simulate(seed, alpha=alpha)
    peers, children, order = s.graph()
    series = {f: s.series[f] for f in range(len(s.tier))}
    days = np.arange(series_cfg["L"] - 1, s.series.shape[1])
    base = H.HaoConfig(**series_cfg, recent=100, history=100, latch=True, overlap=overlap)
    sim = H.similarity_series(series, peers, days, base.L, base.m, base.tau, base.rho)
    means = {n: H.mean_similarity(S, k) for nodes, S in sim.values() for k, n in enumerate(nodes)}
    trig = H.trigger_table(means, len(days), base, 1)
    rows = []
    for g in graph_cfgs:
        cfg = H.HaoConfig(**series_cfg, **g, recent=100, history=100, latch=True, overlap=overlap)
        res = H.assemble(sim, trig, children, order, days, cfg)
        cand, t_det = set(), None
        for r in res:
            if r["day"] < s.t0:
                continue
            cand |= set(r["edges"])
            if t_det is None and s.true_edge in r["edges"]:
                t_det = r["day"]
        pre = set().union(*[set(r["edges"]) for r in res if r["day"] < s.t0] or [set()])
        rows.append(dict(detected=t_det is not None, delay=None if t_det is None else t_det - s.t0,
                         precision=(1.0 / len(cand)) if s.true_edge in cand else 0.0, n_candidates=len(cand),
                         n_pre=len(pre), n_edges=len(s.edges)))
    return seed, rows


def baseline(seed, alpha=1.0):
    s = HS.simulate(seed, alpha=alpha)
    b = s.true_edge[1]
    x = s.series[b]
    below = np.where(x[s.t0:] < np.percentile(x[:s.t0], 5))[0]
    return dict(detected=bool(len(below)), delay=int(below[0]) if len(below) else None)


def summarise(rows):
    d = [r["delay"] for r in rows if r["detected"]]
    out = dict(trials=len(rows), detection_rate=float(np.mean([r["detected"] for r in rows])),
               delay_mean=float(np.mean(d)) if d else None, delay_sd=float(np.std(d)) if d else None)
    for k in ("precision", "n_candidates", "n_pre", "n_edges"):
        if k in rows[0]:
            out[k] = float(np.mean([r[k] for r in rows]))
    return out


def main():
    t0 = time.time()
    out = dict(selection_seeds="1000-1029", report_seeds="0-99", paper=dict(
        proposed=dict(detection_rate=0.80, delay_mean=11.0, accuracy=0.73),
        baseline=dict(detection_rate=0.21, delay_mean=1.0, accuracy=0.47)))
    with Pool(3) as pool:
        scores = {}
        for sc in SERIES_GRID:
            res = pool.map(trial, [(s, sc, GRAPH_GRID, 1.0, "children") for s in range(1000, 1030)])
            for j, g in enumerate(GRAPH_GRID):
                rows = [r[1][j] for r in res]
                # detection must beat the share of edges flagged, otherwise flagging everything would win
                chance = np.mean([r["n_candidates"] / r["n_edges"] for r in rows])
                scores[json.dumps({**sc, **g})] = float(np.mean([r["detected"] for r in rows]) - chance)
            print(sc, round(time.time() - t0), flush=True)
        best = json.loads(max(scores, key=scores.get))
        sc = {k: best[k] for k in ("L", "m", "rho")}
        g = [{k: best[k] for k in ("eta", "theta", "persist")}]
        out["selected"] = best
        out["selection_score"] = max(scores.values())
        for name, overlap in (("proposed", "children"), ("proposed_literal_overlap", "literal")):
            res = pool.map(trial, [(s, sc, g, 1.0, overlap) for s in range(100)])
            rows = [r[1][0] for r in res]
            out[name] = summarise(rows)
            out[name]["chance_detection"] = float(np.mean([r["n_candidates"] / r["n_edges"] for r in rows]))
    out["baseline"] = summarise([baseline(s) for s in range(100)])
    out["runtime_s"] = time.time() - t0
    os.makedirs(D.OUT, exist_ok=True)
    json.dump(out, open(os.path.join(D.OUT, "hao_fidelity.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
