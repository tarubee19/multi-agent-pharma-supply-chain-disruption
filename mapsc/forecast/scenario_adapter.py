"""
Phase 4 - adapter between Phase 4 scenario events and the UNCHANGED v1 physics simulator.

    twin = network_twin("test", 7)                          # planner's digital twin of the network (v1 parameters)
    base = run(twin, [])                                    # planned maintenance only
    out  = run(twin, to_sim_events(scenario_events, twin))
    m    = impact_metrics(out, base, twin, t)

Twin = the v1 network parameters regenerated from the network seed (identical to the v2 network). Its event list is
reduced to PLANNED MAINTENANCE only (announced in advance); every unplanned / demand event is removed so the twin carries
no hidden future. Impact = scenario run minus baseline run with the same seed (common random numbers).
"""
from __future__ import annotations

import numpy as np

from ..sim import generate as g1
from ..sim import pharmasim as ps
from ..sim2.generate_v2 import SPLITS

WINDOW = 240
SHORT_THR = 0.02


def network_twin(split, i):
    regime = SPLITS["full"][split][0]
    sc = ps.sample_scenario(g1.scenario_seed(split, i), regime)
    sc["events"] = [dict(e) for e in sc["events"] if e["type"] == "planned_maintenance"]
    sc["_split"], sc["_index"], sc["_sid"] = split, i, f"{split}-{i:05d}"
    return sc


def strip_twin(sc):
    """Make any network dict safe to use as a twin: keep planned maintenance only."""
    sc = dict(sc); sc["events"] = [dict(e) for e in sc["events"] if e["type"] == "planned_maintenance"]
    return sc


def _mid(rng_tuple):
    return float(np.mean(rng_tuple))


def to_sim_events(ev_rows, twin):
    """ev_rows: iterable of dicts with node_id, event_type, onset_day, severity, duration, permanent, theta_down,
    theta_up, reject_rate, leadtime_mult, link_id. One dict per affected node (a regional root becomes one capacity
    event per hit node so unaffected sites in the region stay unaffected)."""
    out = []
    E = ps.EVENT_TYPES
    for r in ev_rows:
        k = r["event_type"]; s = int(r["onset_day"])
        end = None if r.get("permanent") else s + max(1, int(round(r["duration"])))
        d = dict(type=k, category="supply", start=s, end=end, _root=r.get("root_id"))
        if k == "discontinuation":
            assert r.get("link_id") is not None and r["link_id"] == r["link_id"], "discontinuation needs a product line (link_id)"
            d.update(tier="product_line", node=f"LINK-{int(r['link_id'])}", end=None)
        elif k == "logistics_disruption":
            d.update(tier="lane", node=r["node_id"], loss=float(r["severity"]),
                     lt_mult=float(r["leadtime_mult"]) if r.get("leadtime_mult") == r.get("leadtime_mult") and r.get("leadtime_mult") is not None else _mid(E[k]["lt_mult"]))
        else:
            td = r.get("theta_down"); tu = r.get("theta_up")
            d.update(tier="node", node=r["node_id"], floor=float(np.clip(1 - r["severity"], 0, 1)),
                     theta_down=float(td) if td == td and td is not None else _mid(E[k]["theta_down"]),
                     theta_up=float(tu) if tu == tu and tu is not None else _mid(E[k]["theta_up"]))
            if k == "quality_failure":
                rj = r.get("reject_rate")
                d["reject"] = float(rj) if rj == rj and rj is not None else _mid(E[k]["reject"])
        out.append(d)
    return out


def run(twin, extra):
    sc = dict(twin)
    evs = [dict(e) for e in twin["events"]] + [{k: v for k, v in e.items() if not k.startswith("_")} for e in extra]
    for j, e in enumerate(evs):
        e["event_id"] = j
    sc["events"] = evs
    return ps.simulate(sc)


def exposure(twin, node_id):
    """Graph exposure of a node: downstream manufacturer sites, product lines and products (no simulation)."""
    M, A, LK, P = twin["manufacturers"], twin["api_suppliers"], twin["links"], twin["products"]
    mid = {m["node_id"]: m["idx"] for m in M}; aid = {a["node_id"]: a["idx"] for a in A}
    if node_id in mid:
        links = [L["link_id"] for L in LK if L["mfr"] == mid[node_id]]
        sites = [node_id]; apis = []
    else:
        a = aid[node_id]
        pairs = {(x["mfr"], x["molecule"]) for x in twin["mfr_molecule"] if x["api_node"] == a}
        links = [L["link_id"] for L in LK if (L["mfr"], P[L["product"]]["molecule_id"]) in pairs]
        sites = sorted({M[m]["node_id"] for m, _ in pairs}); apis = [node_id]
    prods = sorted({P[LK[l]["product"]]["product_id"] for l in links})
    return dict(sites=sites, apis=apis, links=links, products=prods)


def impact_metrics(out, base, twin, t, window=WINDOW):
    T = out["product"]["demand"].shape[1]
    W = slice(min(t + 1, T - 1), min(t + 1 + window, T))
    dem = base["product"]["demand"][:, W]; un, ub = out["product"]["unmet"][:, W], base["product"]["unmet"][:, W]
    crit = np.array([bool(p["critical"]) for p in twin["products"]])
    sd = (un > SHORT_THR * np.maximum(dem, 1e-9)) & ~(ub > SHORT_THR * np.maximum(dem, 1e-9))
    ce, cb = out["link"]["cap_eff"][:, W], base["link"]["cap_eff"][:, W]
    imp_link = ((ce / np.maximum(cb, 1e-9)) < 0.9).any(1)
    M = twin["manufacturers"]
    sites = sorted({M[L["mfr"]]["node_id"] for L, f in zip(twin["links"], imp_link) if f})
    inv_o, inv_b = out["product"]["inventory"][:, W], base["product"]["inventory"][:, W]
    depl = np.clip(1 - inv_o.min(1) / np.maximum(inv_b.mean(1), 1e-9), 0, 1)
    rb, ro = base["link"]["receipts"][:, W].sum(), out["link"]["receipts"][:, W].sum()
    api = np.clip(base["link"]["api_scale"][:, W] - out["link"]["api_scale"][:, W], 0, None)
    return dict(unmet_frac=float((un - ub).sum() / max(dem.sum(), 1e-9)),
                unmet_frac_critical=float((un - ub)[crit].sum() / max(dem[crit].sum(), 1e-9)) if crit.any() else 0.0,
                shortage_product_days=int(sd.sum()), products_short=int(sd.any(1).sum()),
                lines_impaired=int(imp_link.sum()), sites_impaired=len(sites), max_inventory_depletion=float(depl.max()),
                delivery_shortfall=float((rb - ro) / max(rb, 1e-9)), api_availability_drop=float(api.mean()),
                impaired_sites="|".join(sites))
