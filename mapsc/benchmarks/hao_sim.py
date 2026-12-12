"""Re-implementation of Hao et al.'s four-tier simulator (their §V.A) for verifying our detector implementation.

Specified by the paper: 4 tiers of 10-20 firms; product dependency graph; one supplier per (firm, input); Poisson
demand on final products with drifting rate; new demand joins an order book; firms are processed in random order and
fulfil outstanding orders; an order is made only if the inputs cover its whole quantity (they are then consumed);
shipments reach buyers after all firms are processed; firms then order what their unfinished downstream orders still
require, net of stock and pending receipts; firm series = total inventory; T = 100; edge (s*, b*) disabled (or scaled
by 1 - alpha) from t0 = 40; no exogenous shocks.
NOT specified, assumed here [A]: products per tier and one product per firm, unit coefficients of 1, unlimited
exogenous supply, oldest order tried first, empty start followed by `warmup` unrecorded steps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sample:
    series: np.ndarray                 # (firms, T) firm-level total inventory
    tier: np.ndarray                   # 1 (most upstream) .. 4
    edges: list                        # (supplier, buyer)
    true_edge: tuple
    t0: int
    shipments: dict                    # edge -> (T,) units shipped
    final_inventory_check: float       # mass-balance residual (should be ~0)

    def graph(self):
        n = len(self.tier)
        children = {f: sorted(b for s, b in self.edges if s == f) for f in range(n)}
        peers = {k: [int(f) for f in np.where(self.tier == k)[0]] for k in (1, 2, 3, 4)}
        order = sorted(range(n), key=lambda f: -self.tier[f])
        return peers, children, order


def simulate(seed: int, T: int = 100, t0: int = 40, alpha: float = 1.0, warmup: int = 30,
             products_per_tier: int = 3) -> Sample:
    rng = np.random.default_rng(seed)
    sizes = [int(rng.integers(10, 21)) for _ in range(4)]
    tier = np.repeat([1, 2, 3, 4], sizes)
    nf, P = len(tier), products_per_tier
    prod_tier = np.repeat([1, 2, 3, 4], P)
    M = np.zeros((4 * P, 4 * P))                       # M[j, i] = units of i per unit of j
    for j in range(P, 4 * P):
        prev = np.where(prod_tier == prod_tier[j] - 1)[0]
        for i in rng.choice(prev, size=int(rng.integers(1, 3)), replace=False):
            M[j, i] = 1.0
    product = np.zeros(nf, int)
    for k in (1, 2, 3, 4):
        prods = np.where(prod_tier == k)[0]
        for n, f in enumerate(rng.permutation(np.where(tier == k)[0])):
            product[f] = prods[n % P]
    inputs = {f: [int(i) for i in np.where(M[product[f]] > 0)[0]] for f in range(nf)}
    supplier = {(f, i): int(rng.choice(np.where(product == i)[0])) for f in range(nf) for i in inputs[f]}
    edges = sorted({(s, b) for (b, _), s in supplier.items()})
    finals = [f for f in range(nf) if tier[f] == 4]
    base = rng.uniform(4.0, 10.0, size=len(finals))
    s_star, b_star = edges[int(rng.integers(len(edges)))]
    weekday = rng.integers(0, 3, size=len(finals))     # uniform / weekday- / weekend-dominant
    drift = np.zeros(len(finals))

    inv = np.zeros((nf, 4 * P))                        # inputs on hand
    pending = np.zeros((nf, 4 * P))                    # ordered from the supplier, not yet received
    book = {f: [] for f in range(nf)}                  # unfinished orders held by f: [buyer or None, quantity]
    series = np.zeros((nf, T))
    shipments = {e: np.zeros(T) for e in edges}
    entered = consumed = lost = 0.0
    for step in range(-warmup, T):
        t = step                                       # recorded time; negative during the warm-up
        drift = 0.9 * drift + rng.normal(0, 0.05, len(finals))
        for n, f in enumerate(finals):
            season = 1.0 if weekday[n] == 0 else (1.3 if (t % 7 < 5) == (weekday[n] == 1) else 0.7)
            q = float(rng.poisson(base[n] * season * np.exp(drift[n])))
            if q > 0:
                book[f].append([None, q])
        arrivals = np.zeros((nf, 4 * P))
        for f in rng.permutation(nf):
            f = int(f)
            left = []
            for buyer, q in book[f]:
                cut = alpha if (f, buyer) == (s_star, b_star) and t >= t0 else 0.0
                if cut >= 1.0 or any(inv[f, i] < q * M[product[f], i] - 1e-9 for i in inputs[f]):
                    left.append([buyer, q])            # disabled, or inputs do not cover the whole order
                    continue
                for i in inputs[f]:
                    inv[f, i] -= q * M[product[f], i]
                    consumed += q * M[product[f], i]
                if buyer is None:
                    continue
                arrivals[buyer, product[f]] += q * (1.0 - cut)
                lost += q * cut
                pending[buyer, product[f]] -= q
                if t >= 0:
                    shipments[(f, buyer)][t] += q * (1.0 - cut)
            book[f] = left
        inv += arrivals
        entered += arrivals.sum()
        for f in rng.permutation(nf):                  # order what unfinished downstream orders still require
            f = int(f)
            owed = sum(q for _, q in book[f])
            for i in inputs[f]:
                short = owed * M[product[f], i] - inv[f, i] - pending[f, i]
                if short > 1e-9:
                    book[supplier[(f, i)]].append([f, short])
                    pending[f, i] += short
        if t >= 0:
            series[:, t] = inv.sum(1)
    residual = float(inv.sum() - (entered - consumed))
    return Sample(series, tier, edges, (s_star, b_star), t0, shipments, residual)
