"""PELT (Killick et al. 2012) with CROPS (Haynes et al. 2017), l2 mean-shift cost. Own implementation (spec §18.3)."""
from __future__ import annotations

import math

import numpy as np


def pelt(y, beta: float, min_size: int = 5):
    """Optimal segmentation of y with penalty beta per changepoint -> (changepoints, unpenalised cost)."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 * min_size:
        return [], float(((y - y.mean()) ** 2).sum()) if n else 0.0
    s1 = np.concatenate([[0.0], np.cumsum(y)]).tolist()
    s2 = np.concatenate([[0.0], np.cumsum(y * y)]).tolist()

    def cost(a, b):
        d = s1[b] - s1[a]
        return s2[b] - s2[a] - d * d / (b - a)

    F = [-beta] + [math.inf] * n
    last = [0] * (n + 1)
    cand = [0]
    for t in range(min_size, n + 1):
        vals = [F[s] + cost(s, t) for s in cand]
        k = min(range(len(vals)), key=vals.__getitem__)
        F[t], last[t] = vals[k] + beta, cand[k]
        cand = [s for s, v in zip(cand, vals) if v <= F[t]]
        if t - min_size + 1 >= min_size:
            cand.append(t - min_size + 1)
    cps, t = [], n
    while t > 0:
        t = last[t]
        if t > 0:
            cps.append(t)
    cps.reverse()
    bounds = [0] + cps + [n]
    return cps, float(sum(cost(a, b) for a, b in zip(bounds[:-1], bounds[1:])))


def crops(y, beta_min: float, beta_max: float, min_size: int = 5, max_runs: int = 30):
    """All optimal segmentations for penalties in [beta_min, beta_max] -> {n_changepoints: (changepoints, cost)}."""
    cache = {}

    def run(b):
        if b not in cache:
            cache[b] = pelt(y, b, min_size)
        return cache[b]

    todo = [(beta_min, beta_max)]
    while todo and len(cache) < max_runs:
        lo, hi = todo.pop()
        (c_lo, q_lo), (c_hi, q_hi) = run(lo), run(hi)
        m_lo, m_hi = len(c_lo), len(c_hi)
        if m_lo <= m_hi + 1:
            continue
        mid = (q_hi - q_lo) / (m_lo - m_hi)                  # penalty at which the two solutions have equal value
        if not lo < mid < hi:
            continue
        c_mid, _ = run(mid)
        if len(c_mid) != m_hi:
            todo += [(lo, mid), (mid, hi)]
    return {len(c): (c, q) for c, q in cache.values()}


def elbow(path: dict):
    """Segmentation at the elbow of (number of changepoints, cost): the point farthest below the end-to-end chord."""
    ms = sorted(path)
    if len(ms) <= 2:
        return path[ms[0]][0]
    x = np.array(ms, float)
    q = np.array([path[m][1] for m in ms], float)
    xn = (x - x[0]) / (x[-1] - x[0])
    qn = (q - q[-1]) / max(q[0] - q[-1], 1e-12)
    return path[ms[int(np.argmax(1.0 - xn - qn))]][0]


def changepoints(y, min_size: int = 5, pen_lo: float = 2.0, pen_hi: float = 50.0):
    """CROPS path over penalties [pen_lo, pen_hi] x sigma^2 log n, elbow choice. sigma^2 from first differences."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 * min_size:
        return []
    d = np.diff(y)
    sig2 = float(np.median(np.abs(d - np.median(d))) / 0.6745) ** 2 / 2.0
    if sig2 <= 1e-12:
        sig2 = float(d.var()) / 2.0
    if sig2 <= 1e-12:
        return []                                            # constant series
    unit = sig2 * math.log(n)
    return elbow(crops(y, pen_lo * unit, pen_hi * unit, min_size))
