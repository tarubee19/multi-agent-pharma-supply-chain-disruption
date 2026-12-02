"""
Economics + closed-loop evaluation layer for PharmaNet-Disrupt (task T6: sourcing / mitigation).

Design goals
  * Does NOT touch the physics or the RNG stream of the dataset: all prices are drawn from an
    independent, deterministic generator, so the released data and labels are unchanged.
  * Gives the buyer a real trade-off when re-allocating orders among suppliers:
        price          cheap suppliers are attractive,
        surge premium  ordering far above a supplier's normal volume is charged extra
                       (on top of the physical capacity / lead-time limits in the simulator),
        shortage cost  unmet demand is penalised (more for critical drugs),
        holding cost   inventory is not free.

Usage
    from economics import evaluate, POLICIES
    m = evaluate(sc, policy=None)                 # default reactive buyer
    m = evaluate(sc, policy=my_policy)            # policy(obs) -> shares per link; obs has
                                                  # t, outstanding, inventory, share, active
Run `python economics.py --scale sample` for the baseline-policy table.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

try:
    from . import pharmasim as ps
except ImportError:
    import pharmasim as ps

HOLD_RATE_YEAR = 0.20          # inventory carrying cost, fraction of unit price per year
SURGE_BLOCK = 28               # surge is assessed on 28-day average receipt rates (receipts are batchy)
SURGE_THRESHOLD = 1.0          # average receipt rate above a link's installed capacity (Kcap) costs a surge premium
PENALTY_MULT = dict(critical=25.0, regular=6.0)   # shortage penalty = mult * unit price per unmet unit

# unit price ranges ($/unit), log-uniform, by dosage form
PRICE_RANGE = dict(oral_solid=(0.03, 1.5), sterile_injectable=(0.8, 60.0), biologic=(25.0, 450.0))
# supplier price factor by region (generic-manufacturing cost structure)
REGION_PRICE = dict(IN=(0.75, 0.95), CN=(0.75, 0.95), EU=(1.00, 1.30), US=(1.10, 1.45), PR=(1.05, 1.35))


def economics(sc: dict) -> dict:
    """Deterministic price table for a scenario (independent RNG; does not alter the simulator)."""
    rng = np.random.default_rng((sc["seed"] ^ 0xEC0DE) & 0xFFFFFFFF)
    P, M, LK = sc["products"], sc["manufacturers"], sc["links"]
    base = np.array([np.exp(rng.uniform(*np.log(PRICE_RANGE[p["dosage_form"]]))) for p in P])
    pen = np.array([PENALTY_MULT["critical" if p["critical"] else "regular"] for p in P]) * base
    price = np.zeros(len(LK)); prem = np.zeros(len(LK))
    for L in LK:
        reg = M[L["mfr"]]["region"]
        price[L["link_id"]] = base[L["product"]] * rng.uniform(*REGION_PRICE[reg])
        prem[L["link_id"]] = rng.uniform(0.15, 0.60)           # surge premium fraction
    return dict(unit_price=price, surge_premium=prem, product_price=base, shortage_penalty=pen)


def cost_breakdown(sc: dict, out: dict, eco: dict | None = None) -> dict:
    eco = eco or economics(sc)
    lp = np.array([L["product"] for L in sc["links"]])
    rec, prd = out["link"], out["product"]
    r = rec["receipts"]                                        # good units received, per link-day
    price, prem = eco["unit_price"], eco["surge_premium"]
    nb = r.shape[1] // SURGE_BLOCK
    rate = r[:, :nb * SURGE_BLOCK].reshape(r.shape[0], nb, SURGE_BLOCK).mean(axis=2)     # (links, blocks)
    excess = np.maximum(0.0, rate - SURGE_THRESHOLD * out["Kcap"][:, None]) * SURGE_BLOCK
    purchase = float((r * price[:, None]).sum())
    surge = float((excess * (price * prem)[:, None]).sum())
    hold = float((prd["inventory"] * eco["product_price"][:, None]).sum() * HOLD_RATE_YEAR / 365.0)
    short = float((prd["unmet"] * eco["shortage_penalty"][:, None]).sum())
    dem = float(prd["demand"].sum())
    crit = np.array([p["critical"] for p in sc["products"]])
    unmet = prd["unmet"]
    return dict(purchase_cost=purchase, surge_cost=surge, holding_cost=hold, shortage_cost=short,
                total_cost=purchase + surge + hold + short,
                avoidable_cost=surge + hold + short,           # PRIMARY cost metric: purchase is ~fixed by demand
                fill_rate=1.0 - float(unmet.sum()) / max(dem, 1e-9),
                critical_fill_rate=1.0 - float(unmet[crit].sum()) / max(float(prd["demand"][crit].sum()), 1e-9)
                if crit.any() else 1.0,
                stockout_product_days=int((unmet > 1e-9).sum()),
                critical_stockout_days=int((unmet[crit] > 1e-9).sum()) if crit.any() else 0)


def evaluate(sc: dict, policy=None, out_cache: dict | None = None) -> dict:
    out = ps.simulate(sc, policy=policy)
    m = cost_breakdown(sc, out)
    return m


# --------------------------------------------------------------------------------------
# Reference / baseline sourcing policies
# --------------------------------------------------------------------------------------
def _static(sc):
    LK = sc["links"]
    lp = np.array([L["product"] for L in LK]); share0 = np.array([L["share0"] for L in LK])
    return lp, share0, len(sc["products"])


def policy_static(sc):
    """Never re-allocate: always the contractual shares."""
    _, share0, _ = _static(sc)
    return lambda obs: share0


def policy_equal(sc):
    lp, _, nP = _static(sc)
    cnt = np.bincount(lp, minlength=nP)
    return lambda obs: 1.0 / cnt[lp]


def policy_cheapest(sc):
    """All volume to the cheapest active supplier (the 'give everything to C' strategy)."""
    lp, _, nP = _static(sc)
    price = economics(sc)["unit_price"]
    def f(obs):
        s = np.zeros(len(lp))
        for p in range(nP):
            idx = np.where((lp == p) & obs["active"])[0]
            if len(idx):
                s[idx[np.argmin(price[idx])]] = 1.0
        return s
    return f


def policy_scored(sc, beta=0.0, gamma=1.0, horizon=30, oracle_out=None, cover_ref=None, buffer=0.0, warn_days=45):
    """Parametrised family used by the reference search.
       score_l = share0_l * avail_l**gamma * price_l**(-beta), renormalised per product.
       avail_l: if oracle_out is given -> true mean manufacturer capacity over the next `horizon` days
                (ORACLE: uses hidden truth, only for the reference upper bound);
                else -> exp(-outstanding cover / normal volume), computed from observable orders/receipts."""
    lp, share0, nP = _static(sc)
    price = economics(sc)["unit_price"]
    lm = np.array([L["mfr"] for L in sc["links"]])
    tr = np.array([L["transit_days"] for L in sc["links"]]) + 3.0
    base = np.array([p["base_demand"] for p in sc["products"]])

    def f(obs):
        t = obs["t"]
        if oracle_out is not None:
            c = oracle_out["c_mfr"][lm, t:t + horizon].mean(axis=1) * (oracle_out["line"][:, min(t, oracle_out["line"].shape[1] - 1)] > 0)
            avail = np.maximum(c, 1e-3)
        else:
            cover = obs["outstanding"] / np.maximum(share0 * base[lp], 1e-6)
            avail = np.exp(-np.maximum(0.0, cover - 2.0 * tr) / tr)
        s = share0 * avail ** gamma * price ** (-beta)
        if buffer <= 0.0:
            return s
        # second action: build safety stock ahead of a (predicted) supply drop. With oracle_out this models a
        # PERFECT early warning (capacity of any active supplier of the product drops below 90% in the next warn_days).
        if oracle_out is not None:
            lo = oracle_out["c_mfr"][lm, t:t + warn_days].min(axis=1) * (oracle_out["line"][:, min(t, oracle_out["line"].shape[1] - 1)] > 0)
            hit = (lo < 0.9) & obs["active"]
            risk = np.zeros(nP); np.maximum.at(risk, lp, hit.astype(float))
        else:
            cover = obs["outstanding"] / np.maximum(share0 * base[lp], 1e-6)
            r_l = (cover > 2.0 * tr).astype(float)
            risk = np.zeros(nP); np.maximum.at(risk, lp, r_l)
        return dict(share=s, stock_mult=1.0 + buffer * risk)
    return f


def search_reference(sc, n_iter=6, pop=16, seed=0, oracle=True):
    """Cross-entropy search over (beta, gamma, horizon) for ONE scenario with oracle availability.
    This is a strong reference (best found, multi-start), NOT a proof of the global optimum."""
    rng = np.random.default_rng(seed)
    base_out = ps.simulate(sc) if oracle else None
    mu = np.array([0.5, 1.0, 0.5]); sd = np.array([1.0, 1.0, 0.5])
    best = (np.inf, None)
    for it in range(n_iter):
        cand = np.clip(rng.normal(mu, sd, size=(pop, 3)), [0.0, 0.0, 0.0], [4.0, 6.0, 1.5])
        if it == 0:
            cand[0] = [0.0, 1.0, 0.0]                  # neutral start
            cand[1] = [2.0, 0.0, 0.0]                  # price-greedy start (different basin)
            cand[2] = [0.0, 1.0, 0.8]                  # buffer-heavy start (third basin)
        costs = []
        for b, g, bf in cand:
            pol = policy_scored(sc, b, g, 30, base_out if oracle else None, buffer=bf)
            costs.append(evaluate(sc, pol)["total_cost"])
        costs = np.array(costs)
        k = np.argsort(costs)[: max(2, pop // 4)]
        mu, sd = cand[k].mean(0), cand[k].std(0) + 0.05
        if costs[k[0]] < best[0]:
            best = (float(costs[k[0]]), cand[k[0]].tolist())
    return best


POLICIES = dict(default=lambda sc: None, static=policy_static, equal=policy_equal, cheapest=policy_cheapest)


def main():
    import generate as g
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="sample")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--search", action="store_true")
    a = ap.parse_args()
    regime, n = g.SPLITS[a.scale][a.split]
    n = min(n, a.n)
    rows = {k: [] for k in list(POLICIES) + ["observable_scored", "oracle_search"]}
    for i in range(n):
        sc = ps.sample_scenario(g.scenario_seed(a.split, i), regime)
        for k, mk in POLICIES.items():
            rows[k].append(evaluate(sc, mk(sc)))
        rows["observable_scored"].append(evaluate(sc, policy_scored(sc, 0.5, 1.0)))
        if a.search:
            c, th = search_reference(sc)
            rows["oracle_search"].append(dict(total_cost=c, theta=th))
    print(f"{'policy':20s} {'total_cost':>14s} {'fill':>7s} {'crit_fill':>9s}")
    for k, v in rows.items():
        if not v:
            continue
        tc = np.mean([x["total_cost"] for x in v])
        fr = np.mean([x.get("fill_rate", np.nan) for x in v]); cf = np.mean([x.get("critical_fill_rate", np.nan) for x in v])
        print(f"{k:20s} {tc:14,.0f} {fr:7.4f} {cf:9.4f}")


if __name__ == "__main__":
    main()
