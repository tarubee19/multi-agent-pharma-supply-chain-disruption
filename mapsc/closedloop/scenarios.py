"""
Phase 6 - risk and scenario refresh (design §6). Planning side.

refresh_risk(...)       Phase 4 generator at the CURRENT day with the diagnosed-active nodes removed from the ordinary
                        risk set (their F = 0 in Phase 4), learned ('nominal') or 'historical' probabilities.
attach(pdata, ...)      plan scenarios = (Phase 4 scenario s) x (diagnosis branch b), weight w_s * v_b (independence of
                        the ongoing event's residual duration and new onsets - an explicit assumption, not a posterior).
                        Inactive lines become permanent discontinuations (known fact). Availability via the Phase 5
                        `scenario_availability` (v1 capacity physics) on simulator-format events.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ..forecast.scenario_adapter import to_sim_events
from ..prescribe import data as D

MAX_DISRUPTIVE_WITH_BRANCHES = 20


def availability(pd_, twin, sim_events, reject=True):
    """Phase 5 `scenario_availability` + Phase 6 fidelity adapter: quality-failure batch rejection (the v1 simulator
    rejects a fraction `reject` of released output during a quality failure; Phase 5 availability ignored it).
    Applied with the same finished-goods buffer delay as capacity. Phase 5 code is unchanged."""
    A, lead = D.scenario_availability(pd_, twin, None, pd_.t, sim_events=sim_events)
    if not reject:
        return A, lead
    rj = [e for e in sim_events if e.get("type") == "quality_failure" and e.get("reject")]
    if not rj:
        return A, lead
    t, Wn = pd_.t, pd_.W
    days = np.arange(t, t + 7 * Wn)
    L = pd_.links
    for j in range(len(L)):
        f = np.ones(len(days))
        for e in rj:
            if e["node"] == L.mfr.iat[j]:
                dm = days - int(L.fg_days.iat[j])
                on = (dm >= e["start"]) & (dm < (e["end"] if e.get("end") is not None else 10 ** 9))
                f = np.where(on, f * (1 - float(e["reject"])), f)
        if (f < 1).any():
            A[j] = A[j] * f.reshape(Wn, 7).mean(1)
    return A, lead


def refresh_risk(tables, t, twin, fc, gen, active_nodes, mode="nominal", n=200, seed=0):
    return gen.generate(tables, t, fc, twin=twin, n_scenarios=n, seed=seed, probability_mode=mode, simulate=False,
                        correlation=True, active_nodes=list(active_nodes))


def _subsample(sc, k, seed):
    dis = sc[~sc.is_no_disruption]
    if len(dis) <= k:
        return sc
    mass = float(dis.weight.sum())
    pick = dis.sample(k, random_state=seed)
    pick = pick.assign(weight=pick.weight * mass / pick.weight.sum())          # unbiased, rescaled to the same mass
    return pd.concat([sc[sc.is_no_disruption], pick])


def attach(pdata, twin, res, diag, seed=0, down_heuristic=(), reject=True):
    """Returns a new PlanData with A, lead, tau, weights, scen_ids and a summary dict."""
    pd_ = copy.copy(pdata)
    t, Wn = pd_.t, pd_.W
    branches, bw = diag["branches"], np.asarray(diag["branch_w"], float)
    sc = res.scenarios.copy()
    if len(branches) > 1:
        sc = _subsample(sc, MAX_DISRUPTIVE_WITH_BRANCHES, seed)
    disc = [dict(type="discontinuation", category="supply", tier="product_line", node=f"LINK-{int(l)}", start=t - 1, end=None)
            for l in diag["inactive_links"]]
    ev = res.events
    by = {s: g.to_dict("records") for s, g in ev.groupby("scenario_id")} if len(ev) else {}
    res_week = None if diag.get("res_min") is None or len(branches) == 1 else int(np.ceil(diag["res_min"] / 7))
    if down_heuristic:
        pd_.links = pd_.links.assign(down=pd_.links.down | pd_.links.mfr.isin(set(down_heuristic)))
    ids, W_, A, lead, tau = [], [], [], [], []
    for r in sc.itertuples():
        rows = [x for x in by.get(r.scenario_id, [])] if not r.is_no_disruption else []
        for x in rows:                                                     # rolling reuse of an older set: re-anchor
            x["onset_offset"] = int(x["onset_day"]) - t
        sim = to_sim_events(rows, twin) if rows else []
        ts = Wn if not rows else min(Wn, max(0, int(min(x["onset_offset"] for x in rows))) // 7 + D.DETECT_WEEKS)
        for b, (bev, wb) in enumerate(zip(branches, bw)):
            a, ld = availability(pd_, twin, sim + list(bev) + disc, reject=reject)
            ids.append(f"{r.scenario_id}|b{b}"); W_.append(float(r.weight) * wb); A.append(a); lead.append(ld)
            tau.append(min(ts, res_week) if res_week is not None else ts)
    w = np.array(W_); w = w / w.sum()
    pd_.scen_ids, pd_.weights, pd_.A, pd_.lead, pd_.tau = ids, w, np.array(A), np.array(lead), np.array(tau)
    none_w = float(sum(wi for i, wi in zip(ids, w) if i.startswith("S_NONE")))
    summary = dict(n_scen=len(ids), n_branches=len(branches), mass_disruptive=float(1 - none_w) if len(branches) == 1 else None,
                   weight_sum=float(w.sum()), weight_min=float(w.min()),
                   exp_avail_loss=float((w[:, None] * (1 - pd_.A.mean(axis=(1, 2)))[:, None]).sum()))
    return pd_, summary


def node_probs(res, H=30):
    R = res.node_risk
    return {n: float(p) for n, p, a in zip(R.node_id, R[f"F_{H}"], R.active_at_t)}, \
           {n: float(p) for n, p in zip(R.node_id, R[f"p_cal_monotone_{H}"])}
