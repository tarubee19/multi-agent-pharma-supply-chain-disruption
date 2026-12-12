"""Hao, Long, Zheng, Ma & Brintrup (2026), arXiv:2611.41315v1 - recurrence-network early warning and edge localisation.

Steps 1-5 as published; every unspecified setting is an assumption recorded in docs/BENCHMARK_SPEC.md §7.2 and §18.3.
The core (`detect`) works on any DAG with one series per node; the paper's 4-tier simulator and the sim2 adapters
both use it. Nothing here reads labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .changepoint import changepoints


@dataclass(frozen=True)
class HaoConfig:
    L: int = 30                      # window length
    m: int = 1                       # embedding dimension
    tau: int = 1                     # delay
    rho: float = 0.10                # target recurrence rate
    eta: float = 0.8                 # similarity threshold of the peer graph
    theta: float = 0.3               # overlap threshold
    persist: int = 1                 # consecutive evaluations an edge candidate must hold
    history: int = 120               # days of mean similarity given to PELT
    recent: int = 28                 # a changepoint older than this no longer triggers
    min_size: int = 5
    overlap: str = "children"        # children (spec H7 primary) | literal
    latch: bool = False              # stay in localisation mode after the first upward changepoint (paper §IV)


def degree_distribution(window, m=1, tau=1, rho=0.1):
    """Step 1: delay embedding -> recurrence network with recurrence rate rho -> empirical degree distribution."""
    x = np.asarray(window, float)
    N = len(x) - (m - 1) * tau
    Y = np.stack([x[k * tau:k * tau + N] for k in range(m)], axis=1)
    d = np.sqrt(((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
    off = ~np.eye(N, dtype=bool)
    eps = np.quantile(d[off], rho, method="lower")
    R = (d <= eps) & off
    return np.bincount(R.sum(1), minlength=N)[:N] / N


def similarity(p, q):
    """Step 2: 1 - Jensen-Shannon divergence / log 2, in [0, 1]."""
    mid = 0.5 * (p + q)

    def kl(a):
        nz = a > 0
        return float((a[nz] * np.log(a[nz] / mid[nz])).sum())
    return float(np.clip(1.0 - (0.5 * kl(p) + 0.5 * kl(q)) / np.log(2.0), 0.0, 1.0))


def similarity_series(series: dict, peers: dict, days, L, m, tau, rho):
    """For every peer group: pairwise similarity at each day in `days` (window ends at the day, inclusive).
    -> {group: (nodes, S[len(days), k, k])}. Windows that contain NaN give NaN."""
    out = {}
    for g, nodes in peers.items():
        nodes = [n for n in nodes if n in series]
        if len(nodes) < 2:
            continue
        S = np.full((len(days), len(nodes), len(nodes)), np.nan)
        for i, t in enumerate(days):
            if t + 1 < L:
                continue
            P = []
            for n in nodes:
                w = series[n][t - L + 1:t + 1]
                P.append(degree_distribution(w, m, tau, rho) if np.isfinite(w).all() else None)
            for a in range(len(nodes)):
                for b in range(a, len(nodes)):
                    if P[a] is not None and P[b] is not None:
                        S[i, a, b] = S[i, b, a] = similarity(P[a], P[b])
        out[g] = (nodes, S)
    return out


def mean_similarity(S, v):
    others = [k for k in range(S.shape[1]) if k != v]
    x = S[:, v, others]
    cnt = np.isfinite(x).sum(1)
    return np.where(cnt > 0, np.nansum(x, 1) / np.maximum(cnt, 1), np.nan)


def triggered(mean_sim, i, cfg: HaoConfig, step: int):
    """Step 3 on I(1..i) only: is the latest changepoint a recent upward shift? `step` = days between evaluations."""
    n_hist = cfg.history
    hist = mean_sim[max(0, i - n_hist // step + 1):i + 1]
    hist = hist[np.isfinite(hist)]
    min_size = max(2, int(round(cfg.min_size / step)) if step > 1 else cfg.min_size)
    cps = changepoints(hist, min_size)
    if not cps:
        return False
    k = cps[-1]
    prev = cps[-2] if len(cps) > 1 else 0
    return (len(hist) - k) * step <= max(cfg.recent, min_size * step) and hist[k:].mean() > hist[prev:k].mean()


def affected_set(Si, v, eta):
    """Step 4: thresholded peer graph; Fiedler sign group of v (connected component if disconnected)."""
    A = np.where(np.nan_to_num(Si, nan=0.0) > eta, np.nan_to_num(Si, nan=0.0), 0.0)
    np.fill_diagonal(A, 0.0)
    comp, stack = {v}, [v]
    while stack:
        u = stack.pop()
        for w in np.where(A[u] > 0)[0]:
            if int(w) not in comp:
                comp.add(int(w))
                stack.append(int(w))
    if len(comp) < len(A) or len(A) < 3:
        return comp
    lap = np.diag(A.sum(1)) - A
    f = np.linalg.eigh(lap)[1][:, 1]
    side = f >= 0
    return {k for k in range(len(A)) if side[k] == side[v]}


def localise(order, children, C, theta, overlap="children"):
    """Step 5. order: nodes from the most downstream tier upward; C: {node: affected set} of triggered nodes.
    -> {edge (parent, child): score}."""
    sent = {n: set(s) for n, s in C.items()}              # what each node forwards to its parents
    edges = {}
    for p in order:
        ch = children.get(p, [])
        down = set().union(*[sent[v] for v in ch if v in sent]) if ch else set()
        if not down:
            continue
        down_children = down & set(ch)
        own = C.get(p, set())
        if overlap == "literal":
            if not own:
                continue
            ref, cmp = own, down
        else:
            ref = set().union(*[set(children.get(u, [])) for u in own]) if own else set()
            cmp = down_children
        ov = len(cmp & ref) / len(cmp | ref) if (cmp | ref) else 0.0
        if ov < theta:
            for v in down_children:
                edges[(p, v)] = max(edges.get((p, v), 0.0), 1.0 - ov)
        elif own:
            sent[p] = set(own)                              # merged evidence travels upstream as p's group
    return edges


def detect(series: dict, peers: dict, children: dict, order: list, days, cfg: HaoConfig, sim=None):
    """Run the monitoring loop on `days` (indices into the series).
    -> list per day of dict(day, triggered {node: affected set}, edges {edge: score}) with persistence applied."""
    days = np.asarray(days)
    step = int(np.median(np.diff(days))) if len(days) > 1 else 1
    sim = sim if sim is not None else similarity_series(series, peers, days, cfg.L, cfg.m, cfg.tau, cfg.rho)
    means = {n: mean_similarity(S, k) for nodes, S in sim.values() for k, n in enumerate(nodes)}
    trig = trigger_table(means, len(days), cfg, step)
    return assemble(sim, trig, children, order, days, cfg)


def trigger_table(means, n_days, cfg, step):
    out = {}
    for n, m in means.items():
        on, row = False, []
        for i in range(n_days):
            on = (cfg.latch and on) or triggered(m, i, cfg, step)
            row.append(on)
        out[n] = row
    return out


def assemble(sim, trig, children, order, days, cfg):
    """Steps 4-5 and persistence (separate from step 3 so eta / theta / persist can be varied cheaply)."""
    streak, out = {}, []
    for i, t in enumerate(days):
        C = {}
        for nodes, S in sim.values():
            for k, n in enumerate(nodes):
                if trig[n][i]:
                    C[n] = {nodes[j] for j in affected_set(S[i], k, cfg.eta)}
        edges = localise(order, children, C, cfg.theta, cfg.overlap)
        streak = {e: streak.get(e, 0) + 1 for e in edges}
        out.append(dict(day=int(t), triggered=C, edges={e: s for e, s in edges.items() if streak[e] >= cfg.persist}))
    return out
