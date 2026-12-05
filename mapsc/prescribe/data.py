"""
Phase 5 - planning data for the two-stage programme at decision day t (docs/v2/PHASE5_DESIGN.md §1).

Inputs are OBSERVABLE only: observable tables (Phase 3 filter), the planner's digital twin (v1 network
parameters, planned maintenance only), Phase 4 scenario events and weights, and the set of nodes known to be
disrupted now. Hidden truth (true events, true capacities) is never read here.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..forecast.features import observable_tables
from ..forecast.scenario_adapter import strip_twin, to_sim_events
from ..sim import economics as eco_mod
from ..sim import pharmasim as ps

W = 26
M_LEVELS = (1.0, 1.25, 1.5, 2.0, 3.0)
DETECT_WEEKS = 3
HOLD_CATS = {"warning_letter", "inspection_findings", "corrective_action", "regulatory_action"}
ONGOING_FACTOR, ONGOING_WEEKS = 0.3, 8


@dataclass
class PlanData:
    t: int
    W: int
    products: list                  # product ids
    links: pd.DataFrame             # one row per link: product, mfr, api, Kcap, surge, price, prem, lead, share0, held, down
    demand: np.ndarray              # (P, W) weekly demand forecast
    base_stock: np.ndarray          # (P,) B_p = daily demand * (Lhat + Rv + safety)
    I0: np.ndarray                  # (P,) observed inventory at t
    outstanding: np.ndarray         # (L,) observed outstanding orders at t
    price: np.ndarray               # (P,) product price
    penalty: np.ndarray             # (P,) shortage penalty per unit
    critical: np.ndarray            # (P,) bool
    scen_ids: list = field(default_factory=list)
    weights: np.ndarray = None      # (S,)
    A: np.ndarray = None            # (S, L, W) availability
    lead: np.ndarray = None         # (S, L, W) lead in weeks for shipments made in week w
    tau: np.ndarray = None          # (S,) detection week
    meta: dict = field(default_factory=dict)


def _peak(P, p, N):
    return (1.0 + P[p]["season_amp"]) * (1.0 + max(0.0, P[p]["trend_per_year"])) ** (N / 365.0)


def demand_shape(twin, t, W):
    """Deterministic mean demand shape (season x trend x weekday) from twin parameters - no noise draws."""
    P = twin["products"]
    days = np.arange(t, t + 7 * W)
    start = np.datetime64(twin["start_date"])
    dates = start + days
    doy = ((dates - dates.astype("datetime64[Y]")).astype(int)).astype(float)
    dow = ((dates.astype("datetime64[D]").view("int64") - 4) % 7)
    out = np.zeros((len(P), W))
    for i, p in enumerate(P):
        m = p["base_demand"] * (1 + p["season_amp"] * np.cos(2 * np.pi * (doy - p["season_peak_doy"]) / 365.0)) \
            * (1 + p["trend_per_year"]) ** (days / 365.0) * np.where(dow >= 5, p["weekend_factor"], 1.0)
        out[i] = m.reshape(W, 7).sum(1)
    return out


def observed_state(tables_root, split, sid, t):
    """Observed inventory / demand / outstanding at t (product_daily, link_daily *_obs columns only)."""
    rd = lambda name, cols: pd.concat([pd.read_parquet(f, columns=cols, filters=[("scenario_id", "==", sid)])
                                       for f in sorted(glob.glob(os.path.join(tables_root, split, name, "*.parquet")))])
    pdd = rd("product_daily", ["scenario_id", "product_id", "day", "demand_obs", "inventory_obs"])
    ld = rd("link_daily", ["scenario_id", "link_id", "day", "outstanding_obs"])
    pdd = pdd[pdd.day <= t].sort_values(["product_id", "day"]); ld = ld[ld.day <= t].sort_values(["link_id", "day"])
    inv = pdd.groupby("product_id").inventory_obs.apply(lambda s: s.ffill().iloc[-1] if s.notna().any() else 0.0)
    dem = pdd[pdd.day > t - 28].groupby("product_id").demand_obs.mean()
    out = ld.groupby("link_id").outstanding_obs.apply(lambda s: s.ffill().iloc[-1] if s.notna().any() else 0.0)
    out28 = ld[ld.day > t - 28].groupby("link_id").outstanding_obs.mean()          # for the observed (Little's law) lead
    return inv.to_dict(), dem.to_dict(), out.to_dict(), out28.to_dict()


def regulatory_holds(tables, t):
    a = observable_tables(tables)["alerts_v2"]
    a = a[(a.observation_time <= t) & (a.observation_time > t - 180) & a.duplicate_of.isna()]
    a = a[a.reported_category.isin(HOLD_CATS) & (a.source != "unverified report")]
    from ..forecast.features import resolve
    held = set()
    for txt in a.entity_text:
        nid, _, _ = resolve(txt)
        if nid:
            held.add(nid)
    return held


def build(twin, t, state, held=(), down=(), W_=W):
    """Static (scenario-free) part of PlanData."""
    twin = strip_twin(twin)
    P, M, A_, LK, MM = twin["products"], twin["manufacturers"], twin["api_suppliers"], twin["links"], twin["mfr_molecule"]
    N = ps.BURN_IN + twin["T"]
    eco = eco_mod.economics(twin)
    inv, dem, outs = state[:3]
    out28 = state[3] if len(state) > 3 else {}
    mm = {(x["mfr"], x["molecule"]): x for x in MM}
    rows = []
    for L in LK:
        p = L["product"]; m = M[L["mfr"]]; x = mm[(L["mfr"], P[p]["molecule_id"])]; a = A_[x["api_node"]]
        nominal = P[p]["base_demand"] * L["share0"]
        rows.append(dict(link=L["link_id"], product=p, mfr=m["node_id"], api=a["node_id"], share0=L["share0"],
                         Kcap=nominal * _peak(P, p, N) * (1 + m["headroom"]), surge_max=m["surge_max"],
                         price=eco["unit_price"][L["link_id"]], prem=eco["surge_premium"][L["link_id"]],
                         lead=int(np.ceil((L["qc_days"] + L["transit_days"] + 3) / 7)), transit=L["transit_days"],
                         fg_days=m["fg_days"], api_stock_days=m["api_stock_days"], cold=bool(P[p]["cold_chain"]),
                         held=(m["node_id"] in held) or (a["node_id"] in held), down=m["node_id"] in down))
    links = pd.DataFrame(rows)
    shape = demand_shape(twin, t, W_)
    scale = np.array([dem.get(p, P[p]["base_demand"]) / max(P[p]["base_demand"], 1e-9) for p in range(len(P))])
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    demand = shape * scale[:, None]
    # Effective order-to-receipt lead from OBSERVED history (Little's law: mean outstanding / mean order flow over the
    # last 28 days), capped by the structural lead. Suppliers often ship from finished-goods stock, so the structural
    # qc+transit lead overstates the pipeline and the plan's inventory would otherwise drift down (design rev. 1).
    links["lead_struct"] = links.lead
    for j in range(len(links)):
        o = out28.get(int(links.link.iat[j]), np.nan); p = int(links["product"].iat[j])
        flow = dem.get(p, np.nan) * 7 * links.share0.iat[j]
        if np.isfinite(o) and np.isfinite(flow) and flow > 1e-9:
            links.loc[j, "lead"] = int(np.clip(np.ceil(o / flow), 1, links.lead_struct.iat[j]))
    Lhat = np.zeros(len(P)); np.add.at(Lhat, links["product"].to_numpy(), links.share0 * (links.transit + 3))
    base_stock = demand[:, :4].sum(1) / 28 * (Lhat + np.array([p["review_period"] + p["safety_days"] for p in P]))
    return PlanData(t=t, W=W_, products=list(range(len(P))), links=links, demand=demand, base_stock=base_stock,
                    I0=np.array([max(inv.get(p, 0.0), 0.0) for p in range(len(P))]),
                    outstanding=np.array([max(outs.get(l, 0.0), 0.0) for l in range(len(LK))]),
                    price=eco["product_price"], penalty=eco["shortage_penalty"], critical=np.array([p["critical"] for p in P]),
                    meta=dict(held=sorted(held), down=sorted(down)))


def scenario_availability(pdata, twin, ev_rows, t, sim_events=None):
    """Availability A (L, W) and lead (L, W) for ONE scenario's events (list of Phase 4 event dicts, or v1 simulator
    event dicts via sim_events), via the v1 capacity ODE (`pharmasim._capacity_path`) with the finished-goods / API
    stock buffers as delays. Regional events ("REGION-r") apply to every node of the region, as in the simulator."""
    Wn = pdata.W; nd = t + 7 * Wn + 400
    sim_ev = sim_events if sim_events is not None else (to_sim_events(ev_rows, twin) if ev_rows else [])
    L = pdata.links
    region = {x["node_id"]: x["region"] for x in twin["manufacturers"] + twin["api_suppliers"]}
    cap = {}

    def path(node):
        if node not in cap:
            evs = [e for e in sim_ev if "floor" in e and (e["node"] == node or e["node"] == f"REGION-{region[node]}")]
            cap[node] = ps._capacity_path(nd, evs, 0)[0] if evs else np.ones(nd)
        return cap[node]
    days = np.arange(t, t + 7 * Wn)
    A = np.ones((len(L), Wn)); lead = np.tile(L.lead.to_numpy()[:, None], (1, Wn)).astype(int)
    for j, r in L.iterrows():
        cm = path(r.mfr); ca = path(r.api)
        dm = np.clip(days - int(r.fg_days), 0, nd - 1); da = np.clip(days - int(r.fg_days + r.api_stock_days), 0, nd - 1)
        a = np.minimum(cm[dm], ca[da])
        for e in sim_ev:
            if e["type"] == "discontinuation" and e["node"] == f"LINK-{int(r.link)}":
                a = np.where(days >= e["start"], 0.0, a)
            if e["type"] == "logistics_disruption" and e["node"] == r.mfr:
                on = (days >= e["start"]) & (days < (e["end"] if e["end"] is not None else nd))
                a = np.where(on, a * (1 - e["loss"] * (1.0 if r.cold else 0.2)), a)
                wk = on.reshape(Wn, 7).any(1)
                lead[j] = np.where(wk, int(np.ceil((r.lead * 7 + r.transit * (e["lt_mult"] - 1)) / 7)), lead[j])
        if r.down:
            a[: 7 * ONGOING_WEEKS] = np.minimum(a[: 7 * ONGOING_WEEKS], ONGOING_FACTOR)
        A[j] = a.reshape(Wn, 7).mean(1)
    return A, lead


def attach_scenarios(pdata, twin, res, max_scen=None, seed=0):
    """Attach Phase 4 ScenarioResult (events + weights). S_NONE is always kept with its weight. If max_scen is set and
    there are more disruptive scenarios, a uniform random subset of max_scen is kept and RESCALED to the original
    disruptive probability mass (unbiased Monte Carlo reduction; disruptive draws are equally weighted)."""
    sc = res.scenarios.copy()
    if max_scen is not None and (~sc.is_no_disruption).sum() > max_scen:
        dis = sc[~sc.is_no_disruption]
        mass = float(dis.weight.sum())
        pick = dis.sample(max_scen, random_state=seed)
        pick = pick.assign(weight=pick.weight * mass / pick.weight.sum())
        sc = pd.concat([sc[sc.is_no_disruption], pick])
    ids = list(sc.scenario_id)
    ev = res.events
    A, lead, tau = [], [], []
    for sid in ids:
        rows = ev[ev.scenario_id == sid].to_dict("records") if sid != "S_NONE" else []
        a, ld = scenario_availability(pdata, twin, rows, pdata.t)
        A.append(a); lead.append(ld)
        tau.append(min(pdata.W, int(min(r["onset_offset"] for r in rows) // 7) + DETECT_WEEKS) if rows else pdata.W)
    pdata.scen_ids = ids; pdata.weights = sc.set_index("scenario_id").weight.loc[ids].to_numpy(float)
    pdata.weights = pdata.weights / pdata.weights.sum()
    pdata.A, pdata.lead, pdata.tau = np.array(A), np.array(lead), np.array(tau)
    return pdata
