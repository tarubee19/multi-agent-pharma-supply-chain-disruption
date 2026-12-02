"""
Recovery-planning instances built from the simulated pharma network, and their ground-truth evaluation.

One instance = one supply disruption in one scenario, at the moment the system decides to act (decision day t_d).
The hospital must cover the supply it will lose from the disrupted supplier link(s) over the next H weeks by
  - using its own stock, and
  - ordering replacement volume from alternative manufacturers (already-approved ones, or capable ones that need a
    technology transfer / qualification first).
Alternative manufacturers share one spare-capacity pool across all products -> products compete for it
(this coupling is what makes greedy selection sub-optimal).

Everything the agents may use is in `Instance.obs` (observable at t_d). Hidden truth for scoring is in
`Instance.truth` and is only read by `evaluate()`.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sim import economics as eco_mod
from .sim import pharmasim as ps

H_WEEKS = 34
EMERGENCY_PREMIUM = 1.15
HOLD_WEEK = 0.20 / 52
QUAL_DAYS_TYPICAL = {"oral_solid": 30, "sterile_injectable": 60, "biologic": 90}
REGION_MID = {k: float(np.mean(v)) for k, v in eco_mod.REGION_PRICE.items()}


def _h(*a):
    return int(hashlib.sha256("/".join(map(str, a)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


@dataclass
class Instance:
    sid: str
    event_id: int
    t_d: int
    products: list                     # product ids in the instance
    sites: list                        # candidate alternative manufacturers (node ids)
    obs: dict = field(default_factory=dict)
    truth: dict = field(default_factory=dict)


class SplitData:
    """Lazy access to one split (static tables + the few daily columns planning needs)."""

    def __init__(self, root, split):
        self.root, self.split = root, split
        rd = lambda t: pd.read_parquet(os.path.join(root, split, f"{t}.parquet"))
        self.scen = rd("scenarios").set_index("scenario_id"); self.nodes = rd("nodes"); self.prods = rd("products")
        self.links = rd("links"); self.mm = rd("mfr_molecule"); self.events = rd("events"); self.alerts = rd("alerts")
        files = lambda t: sorted(glob.glob(os.path.join(root, split, t, "*.parquet")))
        self.ld = pd.concat([pd.read_parquet(f, columns=["scenario_id", "link_id", "day", "share", "true_eff_capacity"]) for f in files("link_daily")])
        self.pd_ = pd.concat([pd.read_parquet(f, columns=["scenario_id", "product_id", "day", "demand_obs", "inventory_obs"]) for f in files("product_daily")])
        self.nd = pd.concat([pd.read_parquet(f, columns=["scenario_id", "node_id", "day", "true_capacity"]) for f in files("node_daily")])
        self._g = {}

    def scenario(self, sid):
        if sid not in self._g:
            f = lambda df: df[df.scenario_id == sid]
            ld = f(self.ld).sort_values(["link_id", "day"]); pdd = f(self.pd_).sort_values(["product_id", "day"])
            nd = f(self.nd).sort_values(["node_id", "day"])
            nL, nP = ld.link_id.nunique(), pdd.product_id.nunique()
            node_ids = list(nd.node_id.unique())
            sc_row = self.scen.loc[sid]
            sc = ps.sample_scenario(int(sc_row.seed), sc_row.regime)
            self._g = {sid: dict(
                links=f(self.links).set_index("link_id"), nodes=f(self.nodes).set_index("node_id"),
                prods=f(self.prods).set_index("product_id"), mm=f(self.mm), events=f(self.events), alerts=f(self.alerts),
                share=ld.share.to_numpy().reshape(nL, -1), cap_true=ld.true_eff_capacity.to_numpy().reshape(nL, -1),
                demand=pdd.demand_obs.ffill().fillna(0).to_numpy().reshape(nP, -1),
                inv=pdd.inventory_obs.ffill().fillna(0).to_numpy().reshape(nP, -1),
                node_cap=dict(zip(node_ids, nd.true_capacity.to_numpy().reshape(len(node_ids), -1))),
                price=eco_mod.economics(sc)["product_price"], penalty=eco_mod.economics(sc)["shortage_penalty"])}
        return self._g[sid]


def build_instance(D: SplitData, ev_row, t_d, est_sev=None):
    """ev_row: a row of the events table (a supply event). t_d: decision day (from the detecting agent)."""
    S = D.scenario(ev_row.scenario_id)
    links, nodes, prods = S["links"], S["nodes"], S["prods"]
    aff = [l for l in json.loads(ev_row.affected_links) if S["share"][l, max(t_d - 1, 0)] > 0.02 or S["share"][l, max(ev_row.start_day - 30, 0)] > 0.02]
    if not aff:
        return None
    mfr_nodes = [n for n in nodes.index if n.startswith("MFR")]
    P = sorted({int(links.loc[l, "product_id"]) for l in aff})
    disrupted_sites = {links.loc[l, "manufacturer"] for l in aff}
    weeks = np.arange(H_WEEKS)
    # common evaluation window for every method: starts 2 weeks before the disruption (index origin only; agents
    # cannot act before t_d, and their planning gap for weeks before t_d is zero because stock at t_d reflects it)
    w0 = max(int(ev_row.start_day) - 14, 0)
    day0 = w0
    # ---------------- observable facts at t_d ----------------
    d28 = {p: float(S["demand"][p, max(0, t_d - 28):t_d + 1].mean()) for p in P}
    v_link = {l: float(S["share"][l, max(t_d - 1, 0)] if S["share"][l, max(t_d - 1, 0)] > 0.02 else S["share"][l, max(ev_row.start_day - 30, 0)])
              * d28[int(links.loc[l, "product_id"])] for l in aff}
    forms_by_site = {m: set(prods.loc[links[links.manufacturer == m].product_id, "dosage_form"]) for m in mfr_nodes}
    approved = {(int(r.product_id), r.manufacturer) for r in links.reset_index().itertuples()}
    declared_spare = {m: float((links[links.manufacturer == m].capacity_daily - links[links.manufacturer == m].nominal_daily).clip(lower=0).sum())
                      for m in mfr_nodes}
    # mean daily volume a site normally ships to us = scale for "spare capacity" when a site has no lines for us
    for m in mfr_nodes:
        if declared_spare[m] <= 0:
            declared_spare[m] = 0.15 * float(np.mean(list(d28.values())))
    al = S["alerts"][S["alerts"].day <= t_d][["day", "source", "entity_type", "entity", "reported_cause", "text"]]
    mol = {p: int(prods.loc[p, "molecule_id"]) for p in P}
    mm = S["mm"]
    api_of = {}                        # (site, molecule) -> API supplier it would use
    for p in P:
        srcs = mm[mm.molecule_id == mol[p]]
        for m in mfr_nodes:
            own = srcs[srcs.manufacturer == m]
            api_of[(m, mol[p])] = own.api_supplier.iloc[0] if len(own) else (srcs.api_supplier.iloc[0] if len(srcs) else None)
    cur_api = {l: mm[(mm.manufacturer == links.loc[l, "manufacturer"]) & (mm.molecule_id == mol[int(links.loc[l, "product_id"])])].api_supplier.iloc[0] for l in aff}
    obs = dict(t_d=t_d, w0=w0, dec_days=t_d - w0, demand=d28, inventory={p: float(S["inv"][p, t_d]) for p in P},
               safety_days={p: float(prods.loc[p, "safety_days"]) for p in P},
               affected_links=aff, v_link=v_link, link_product={l: int(links.loc[l, "product_id"]) for l in aff},
               link_site={l: links.loc[l, "manufacturer"] for l in aff}, link_api=cur_api,
               lag_est={l: int(links.loc[l, "qc_release_days"] + links.loc[l, "transit_days"] + 18) for l in aff},
               dosage_form={p: prods.loc[p, "dosage_form"] for p in P}, critical={p: bool(prods.loc[p, "critical"]) for p in P},
               price={p: float(S["price"][p]) for p in P}, penalty={p: float(S["penalty"][p]) for p in P},
               sites=mfr_nodes, site_region={m: nodes.loc[m, "region"] for m in mfr_nodes}, forms_by_site=forms_by_site,
               approved=approved, declared_spare=declared_spare, api_of=api_of, molecule=mol,
               transit={m: int(links[links.manufacturer == m].transit_days.median()) if (links.manufacturer == m).any()
                        else int(ps.TRANSIT_DAYS[nodes.loc[m, "region"]][1]) for m in mfr_nodes},
               qc={p: int(links[links.product_id == p].qc_release_days.median()) for p in P},
               alerts=al, disrupted_sites_obs=sorted(disrupted_sites), est_sev=est_sev)
    # ---------------- hidden truth ----------------
    gap = np.zeros((len(P), H_WEEKS))
    for l in aff:
        p = P.index(int(links.loc[l, "product_id"]))
        lag = int(links.loc[l, "qc_release_days"] + links.loc[l, "transit_days"] + nodes.loc[links.loc[l, "manufacturer"], "fg_stock_days"])
        for w in weeks:
            days = np.arange(day0 + 7 * w, day0 + 7 * w + 7) - lag
            days = days[(days >= 0) & (days < 730)]
            if len(days):
                gap[p, w] += v_link[l] * float((1 - np.clip(S["cap_true"][l, days], 0, 1)).sum())
    avail = {}
    for m in mfr_nodes:
        nc = S["node_cap"][m]
        for p in P:
            api = api_of[(m, mol[p])]
            ac = S["node_cap"].get(api, np.ones(730)) if api else np.ones(730)
            a = np.array([float((nc[d0:d0 + 7] * ac[d0:d0 + 7]).mean()) if d0 < 730 else 1.0
                          for d0 in day0 + 7 * weeks])
            avail[(p, m)] = a
    active_reg = {m for m in mfr_nodes if any((e.event_type == "regulatory_action") and (m in json.loads(e.hit_nodes))
                                              and e.start_day <= t_d and (e.end_day != e.end_day or e.end_day >= t_d)
                                              for e in S["events"].itertuples())}
    eligible, qual_days = {}, {}
    for p in P:
        for m in mfr_nodes:
            form = prods.loc[p, "dosage_form"]
            capable = form in forms_by_site[m]
            eligible[(p, m)] = ((p, m) in approved or capable) and m not in active_reg and m not in disrupted_sites
            qual_days[(p, m)] = 0 if (p, m) in approved else int(QUAL_DAYS_TYPICAL[form] * (0.7 + 0.8 * _h(ev_row.scenario_id, p, m)))
    true_spare = {m: float(((links[links.manufacturer == m].capacity_daily - links[links.manufacturer == m].nominal_daily).clip(lower=0).sum()
                            + nodes.loc[m, "surge_max"] * links[links.manufacturer == m].capacity_daily.sum()) if (links.manufacturer == m).any()
                           else declared_spare[m]) for m in mfr_nodes}
    truth = dict(gap=gap, inv0={p: float(S["inv"][p, w0]) for p in P}, avail=avail, eligible=eligible, qual_days=qual_days, spare=true_spare, event_type=ev_row.event_type,
                 start=int(ev_row.start_day), end=ev_row.end_day, active_reg=active_reg)
    return Instance(ev_row.scenario_id, int(ev_row.event_id), t_d, P, mfr_nodes, obs, truth)


# ----------------------------------------------------------------------------- truth evaluation
def evaluate(inst: Instance, plan: dict):
    """plan: dict (product, site) -> np.array(H_WEEKS) of ordered arrival volume, as planned.
    Truth execution: ineligible orders are rejected (nothing arrives); a pair needing qualification delivers only
    after the TRUE transit+QC+qualification lead; the site delivers at most its TRUE spare capacity x TRUE
    availability (shared pro rata across products); stock covers the gap first; unmet gap is a shortage.
    Cost (relative to the normal supplier's price) = purchase premium + full price of unneeded units + setup
    + shortage penalty + holding."""
    o, tr = inst.obs, inst.truth
    P, H = inst.products, H_WEEKS
    deliv = {}
    infeasible_units = 0.0; planned_units = 0.0
    for (p, m), q in plan.items():
        q = np.asarray(q, float); planned_units += q.sum()
        if q.sum() <= 1e-9:
            continue
        if not tr["eligible"][(p, m)]:
            infeasible_units += q.sum(); continue
        lead_w = int(np.ceil((o["dec_days"] + o["transit"][m] + o["qc"][p] + tr["qual_days"][(p, m)]) / 7))
        arr = np.zeros(H)
        for w in range(H):
            if q[w] > 0:
                arr[max(w, lead_w) if max(w, lead_w) < H else H - 1] += q[w] if max(w, lead_w) < H else 0.0
        deliv[(p, m)] = arr
    # truth availability of each (product, site) pair, then the site's TRUE spare capacity shared pro rata
    for k in deliv:
        deliv[k] = deliv[k] * np.clip(tr["avail"][k], 0, 1)
    for m in inst.sites:
        keys = [k for k in deliv if k[1] == m]
        for w in range(H):
            want = sum(deliv[k][w] for k in keys)
            cap = 7 * tr["spare"][m]
            if want > cap:
                for k in keys:
                    deliv[k][w] *= cap / want
    cost = dict(purchase=0.0, setup=0.0, shortage=0.0, holding=0.0)
    unmet = 0.0; unmet_crit = 0.0; gap_tot = float(tr["gap"].sum())
    for i, p in enumerate(P):
        inv = tr["inv0"][p] - o["safety_days"][p] * o["demand"][p] * 0.5           # stock at window start, keep half the safety stock
        inv = max(inv, 0.0)
        got = np.zeros(H)
        for (pp, m), a in deliv.items():
            if pp == p:
                got += a
                cost["purchase"] += float(a.sum()) * o["price"][p] * (EMERGENCY_PREMIUM * REGION_MID[o["site_region"][m]])
        used_supply = 0.0
        for w in range(H):
            inv += got[w]
            use = min(inv, tr["gap"][i, w]); inv -= use
            u = tr["gap"][i, w] - use
            unmet += u; unmet_crit += u if o["critical"][p] else 0.0
            cost["shortage"] += u * o["penalty"][p]
            cost["holding"] += inv * o["price"][p] * HOLD_WEEK
        covered = float(tr["gap"][i].sum()) - 0.0
        # the hospital would have paid the normal price for the units that were genuinely needed
        need_bought = min(float(got.sum()), covered)
        cost["purchase"] -= need_bought * o["price"][p]
    for (p, m) in plan:
        if np.asarray(plan[(p, m)]).sum() > 1e-9 and tr["eligible"][(p, m)] and (p, m) not in o["approved"]:
            cost["setup"] += setup_cost(o, p)
    total = sum(cost.values())
    return dict(total_cost=total, **cost, unmet_units=unmet, unmet_critical=unmet_crit, gap_units=gap_tot,
                service_level=1.0 - unmet / max(gap_tot, 1e-9) if gap_tot > 0 else 1.0,
                infeasible_share=infeasible_units / max(planned_units, 1e-9) if planned_units > 0 else 0.0,
                n_pairs=int(sum(np.asarray(q).sum() > 1e-9 for q in plan.values())))


def setup_cost(o, p):
    """technology transfer / qualification fixed cost ~ 30 days of the product's normal purchase value"""
    return 30.0 * o["demand"][p] * o["price"][p]
