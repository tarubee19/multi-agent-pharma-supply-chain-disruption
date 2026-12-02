"""
PharmaNet-Disrupt v2 - latent supplier health and hazard-driven disruption onsets.

The v1 network (products, sites, API suppliers, links, planned maintenance, demand surges) is reused unchanged
from the v1 sampler with the v1 seed. All v1 SUPPLY events are discarded and replaced by events whose onset is
sampled DAY BY DAY from a hazard that depends on an evolving hidden health state. Signals are generated later
(signals.py) from the same hidden state; the event time itself is never written into any observable.

Hidden state per node (standardised units, simulated over burn-in + horizon):
  E  equipment degradation   OU(tau 120 d), reduced at the end of planned maintenance and after failures
  Q  quality-system state    OU(tau 60 d) + deviation shocks (1.5/yr) that decay (CAPA) -> most resolve
  Lb labour availability     OU(tau 30 d)
  F  financial stress        per PARENT company: OU(tau 180 d) + distress shocks (0.25/yr), shared by sister sites
  G  regional trade/geopolitical risk, per region: OU(tau 240 d)
  Cp capacity pressure       static (low headroom) + active demand surge in a therapeutic class the site serves
  U  unobserved factor       OU(tau 45 d); drives hazard but NO signal -> disruptions with weak/no warning

Disruption pathways (all onsets are random draws, nothing is scheduled first):
  quality_failure (site)      lambda = r * risk * exp(0.85Q + 0.45E + 0.25Lb + 0.25Cp + 0.3F + 0.65U) / norm
  api_shortage (API node)     lambda = r * risk * exp(0.7Q + 0.5F + 0.45G + 0.25E + 0.65U) / norm
  discontinuation (link)      lambda = r * risk * exp(1.1F + 0.5U) / norm ; notice 0-180 d before the stop
  regulatory_action (site)    inspection -> findings ~ Poisson(exp(0.3 + 0.9Q)) -> NAI / VAI / OAI ;
                              OAI -> warning letter (published 40-150 d later, sometimes AFTER the action)
                              -> action with prob sigmoid(-1 + 0.8Q + 0.5U) after 20-300 d ;
                              plus unwarned actions (sample testing / import alert) at a low rate
  natural_disaster (region)   storm threats with forecasts (lead 2-10 d, revised, often cancelled);
                              p(hit) ~ Beta(2,4); plus unforecast earthquakes / floods
  logistics_disruption (lane) port-congestion threats per corridor (lead 5-21 d, p ~ Beta(2,5)), each exposed
                              site hit with its own delay and severity; plus unforecast lane failures
Severity and duration are drawn from the v1 ranges, shifted by the health state at onset.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from ..sim import pharmasim as ps

BURN = ps.BURN_IN
E1 = ps.EVENT_TYPES
CORRIDOR = {"IN": "IN-WEST-PORTS", "CN": "CN-EAST-PORTS", "EU": "EU-NORTH-SEA", "US": "US-DOMESTIC", "PR": "PR-SAN-JUAN"}
STORM_RATE = {"IN": 0.16, "CN": 0.16, "EU": 0.05, "US": 0.12, "PR": 0.25}   # threats / yr (hurricane / cyclone exposure)
QUAKE_RATE = 0.01
PORT_RATE = 0.35
SUDDEN_LOGI = 0.03
UNWARNED_REG = 0.008
INSPECT_RATE = 0.8
# Rate calibration so that mean per-scenario counts match the v1 catalogue (measured on 200 train scenarios;
# refractory periods and CAPA feedback lower realised rates). Targets v1 event mix, NOT any model metric.
RATE_CAL = dict(quality_failure=1.55, api_shortage=1.23, discontinuation=1.93, regulatory_oai_action=0.40, port=0.60)

BETA_Q = dict(Q=0.85, E=0.45, Lb=0.25, Cp=0.25, F=0.30, U=0.65)
BETA_A = dict(Q=0.70, F=0.50, G=0.45, E=0.25, U=0.65)
BETA_D = dict(F=1.10, U=0.50)


def v2_seed(split, i):
    return int(hashlib.sha256(f"pharmanet-v2/{split}/{i}".encode()).hexdigest()[:8], 16)


def _ou_step(x, tau, sd, rng):
    th = 1.0 / tau
    return x * (1 - th) + sd * math.sqrt(2 * th) * rng.standard_normal(x.shape)


# ----------------------------------------------------------------------------- normalisation constants
_NORM = None


def norms():
    """E[exp(linear predictor)] under the event-free latent process (deterministic Monte Carlo, fixed seed).
    Used so that average onset rates match the v1 catalogue; it is a simulator constant, not a feature."""
    global _NORM
    if _NORM is None:
        rng = np.random.default_rng(20261202)
        n, N = 4000, 900
        Q = np.zeros(n); S = np.zeros(n); E = np.zeros(n); Lb = np.zeros(n); F = np.zeros(n); SF = np.zeros(n)
        G = np.zeros(n); U = np.zeros(n); Cp = rng.normal(0, 0.8, n)
        tq = rng.uniform(30, 120, n); tf = rng.uniform(90, 360, n)
        acc = dict(q=0.0, a=0.0, d=0.0); k = 0
        for t in range(N):
            Q = _ou_step(Q, 60, 0.6, rng); E = _ou_step(E, 120, 1.0, rng); Lb = _ou_step(Lb, 30, 0.7, rng)
            F = _ou_step(F, 180, 0.7, rng); G = _ou_step(G, 240, 1.0, rng); U = _ou_step(U, 45, 1.0, rng)
            S = S * np.exp(-1 / tq) + (rng.random(n) < 1.5 / 365) * rng.uniform(0.8, 2.2, n)
            SF = SF * np.exp(-1 / tf) + (rng.random(n) < 0.25 / 365) * rng.uniform(1.0, 2.5, n)
            if t >= 300:
                Qt, Ft = Q + S, F + SF
                acc["q"] += np.exp(BETA_Q["Q"] * Qt + BETA_Q["E"] * E + BETA_Q["Lb"] * Lb + BETA_Q["Cp"] * Cp + BETA_Q["F"] * Ft + BETA_Q["U"] * U).mean()
                acc["a"] += np.exp(BETA_A["Q"] * Qt + BETA_A["F"] * Ft + BETA_A["G"] * G + BETA_A["E"] * E + BETA_A["U"] * U).mean()
                acc["d"] += np.exp(BETA_D["F"] * Ft + BETA_D["U"] * U).mean()
                k += 1
        _NORM = {key: v / k for key, v in acc.items()}
    return _NORM


def _logu_q(lo_hi, u):
    return float(np.exp(math.log(lo_hi[0]) + u * (math.log(lo_hi[1]) - math.log(lo_hi[0]))))


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


# ----------------------------------------------------------------------------- main sampler
def sample_v2(sc: dict, seed: int, knobs: dict) -> tuple[dict, dict]:
    """sc: v1 scenario dict (network + v1 events). Returns (sc2, truth) where sc2['events'] = v1 planned
    maintenance + demand surges + v2 hazard-driven supply events, and truth holds hidden health paths and the
    causal-chain records used by signals.py."""
    rng = np.random.default_rng(seed)
    T = sc["T"]; N = BURN + T
    M, A, LK, P = sc["manufacturers"], sc["api_suppliers"], sc["links"], sc["products"]
    risk = sc["risk"]; shift = ps.REGIMES[sc["regime"]]["sev_shift"]
    nm = norms()
    nodes = [dict(node_id=m["node_id"], tier="manufacturer", region=m["region"], k=i) for i, m in enumerate(M)]
    nodes += [dict(node_id=a["node_id"], tier="api_supplier", region=a["region"], k=len(M) + j) for j, a in enumerate(A)]
    nN = len(nodes)
    is_m = np.array([n["tier"] == "manufacturer" for n in nodes])
    regions = sorted({n["region"] for n in nodes}); ridx = {r: i for i, r in enumerate(regions)}
    nreg = np.array([ridx[n["region"]] for n in nodes])
    # parent companies: some manufacturers share a parent; some API makers are vertically integrated
    parent = []
    for n in nodes:
        if n["tier"] == "manufacturer" and parent and rng.random() < 0.3:
            parent.append(int(rng.choice([p for p, nn in zip(parent, nodes) if nn["tier"] == "manufacturer"])))
        elif n["tier"] == "api_supplier" and rng.random() < 0.2 and any(is_m):
            parent.append(parent[int(rng.integers(0, is_m.sum()))])
        else:
            parent.append(max(parent, default=-1) + 1)
    parent = np.array(parent); nPar = parent.max() + 1
    # static capacity pressure (low headroom) ; served classes for demand-surge pressure
    head = np.array([M[n["k"]]["headroom"] if n["tier"] == "manufacturer" else A[n["k"] - len(M)]["headroom"] for n in nodes])
    cp_static = np.clip((0.22 - head) / 0.1, -2, 2)
    serves = [set() for _ in nodes]
    for L in LK:
        serves[L["mfr"]].add(P[L["product"]]["therapeutic_class"])
    surge_on = np.zeros((nN, N), bool)
    for e in sc["events"]:
        if e["type"] == "demand_surge":
            cls = e["node"].replace("CLASS-", "")
            for i in range(len(M)):
                if cls in serves[i]:
                    surge_on[i, BURN + e["start"]:BURN + e["end"]] = True
    maint_end = {}
    for e in sc["events"]:
        if e["type"] == "planned_maintenance":
            maint_end.setdefault(BURN + e["end"], []).append(e["node"])
    nid = {n["node_id"]: i for i, n in enumerate(nodes)}
    sterile = np.array([bool({P[L["product"]]["dosage_form"] for L in LK if L["mfr"] == n["k"]} & {"sterile_injectable", "biologic"})
                        if n["tier"] == "manufacturer" else False for n in nodes])
    rq = np.where(sterile, E1["quality_failure"]["rate_sterile"], E1["quality_failure"]["rate_oral"]) * RATE_CAL["quality_failure"]

    # ---------------- state
    Q = rng.normal(0, 0.6, nN); SQ = np.zeros(nN); E = rng.normal(0, 1, nN); Lb = rng.normal(0, 0.7, nN)
    U = rng.normal(0, 1, nN); F = rng.normal(0, 0.7, nPar); SF = np.zeros(nPar); G = rng.normal(0, 1, len(regions))
    tq = rng.uniform(30, 120, nN); tf = rng.uniform(90, 360, nPar)
    H = {k: np.zeros((nN, N), np.float32) for k in ["Q", "E", "Lb", "F", "G", "U", "Cp", "haz_total"]}
    active_until = {}                     # (node, type) -> day index until which that type is active
    events, chain = [], dict(inspections=[], storms=[], ports=[], distress=[], deviations=[])

    def add_event(ev):
        ev["event_id"] = len(events); events.append(ev); return ev

    years_rate = lambda r: r / 365.0 * risk
    # pre-sample external threat processes (independent of node health)
    storms = []
    for r in regions:
        for _ in range(rng.poisson(STORM_RATE[r] * N / 365 * max(risk, 0.3) ** 0.5)):
            d = int(rng.integers(0, N)); p = float(rng.beta(2, 4))
            storms.append(dict(region=r, day=d, p=p, hit=bool(rng.random() < p), lead=int(rng.integers(2, 11))))
    ports = []
    for r in regions:
        if not any(n["region"] == r and n["tier"] == "manufacturer" for n in nodes):
            continue
        for _ in range(rng.poisson(PORT_RATE * RATE_CAL["port"] * N / 365 * risk)):
            d = int(rng.integers(0, N)); p = float(rng.beta(2, 5))
            ports.append(dict(region=r, corridor=CORRIDOR[r], day=d, p=p, hit=bool(rng.random() < p), lead=int(rng.integers(5, 22))))
    storm_by_day = {}; port_by_day = {}
    for s in storms: storm_by_day.setdefault(s["day"], []).append(s)
    for s in ports: port_by_day.setdefault(s["day"], []).append(s)
    pending_reg = []                      # (day, node, inspection record)
    armed = (F + SF) < 0.75

    def sev(lo_hi, z):                    # worse health -> lower residual capacity
        return float(np.clip(rng.uniform(*lo_hi) - shift - 0.08 * max(z, 0), 0.0, 1.0))

    def dur(lo_hi, z):                    # worse health -> longer
        return int(_logu_q(lo_hi, float(np.clip(rng.random() + 0.1 * z, 0, 1))))

    for t in range(N):
        # ---- latent dynamics
        Q = _ou_step(Q, 60, 0.6, rng); E = _ou_step(E, 120, 1.0, rng); Lb = _ou_step(Lb, 30, 0.7, rng)
        U = _ou_step(U, 45, 1.0, rng); F = _ou_step(F, 180, 0.7, rng); G = _ou_step(G, 240, 1.0, rng)
        shock = rng.random(nN) < 1.5 / 365
        if shock.any():
            for i in np.where(shock)[0]:
                amp = float(rng.uniform(0.8, 2.2)); SQ[i] += amp
                chain["deviations"].append(dict(node=i, day=t, amp=amp))
        SQ *= np.exp(-1 / tq)
        fs = rng.random(nPar) < 0.25 / 365
        if fs.any():
            SF[fs] += rng.uniform(1.0, 2.5, fs.sum())
        SF *= np.exp(-1 / tf)
        for nd in maint_end.get(t, []):
            E[nid[nd]] -= 1.2
        Qt = Q + SQ; Ft = (F + SF)[parent]; Gt = G[nreg]; Cp = cp_static + 0.8 * surge_on[:, t]
        H["Q"][:, t] = Qt; H["E"][:, t] = E; H["Lb"][:, t] = Lb; H["F"][:, t] = Ft; H["G"][:, t] = Gt
        H["U"][:, t] = U; H["Cp"][:, t] = Cp
        lq = np.exp(BETA_Q["Q"] * Qt + BETA_Q["E"] * E + BETA_Q["Lb"] * Lb + BETA_Q["Cp"] * Cp + BETA_Q["F"] * Ft + BETA_Q["U"] * U) / nm["q"]
        la = np.exp(BETA_A["Q"] * Qt + BETA_A["F"] * Ft + BETA_A["G"] * Gt + BETA_A["E"] * E + BETA_A["U"] * U) / nm["a"]
        haz_q = np.where(is_m, rq / 365 * risk * lq, 0.0)
        haz_a = np.where(~is_m, E1["api_shortage"]["rate"] * RATE_CAL["api_shortage"] / 365 * risk * la, 0.0)
        H["haz_total"][:, t] = haz_q + haz_a
        inh = t >= BURN
        s0 = t - BURN
        # ---- quality failures / API shortages
        for i in range(nN):
            n = nodes[i]
            if is_m[i] and active_until.get((i, "quality_failure"), -1) < t and rng.random() < 1 - math.exp(-haz_q[i]) and inh:
                q = E1["quality_failure"]
                d = dur(q["dur"], Qt[i])
                add_event(dict(type="quality_failure", category="supply", tier="manufacturer", node=n["node_id"], start=s0,
                               end=s0 + d, floor=sev(q["floor"], Qt[i]), theta_down=float(rng.uniform(*q["theta_down"])),
                               theta_up=float(rng.uniform(*q["theta_up"])), reject=float(rng.uniform(*q["reject"])),
                               v2_pathway="health_hazard"))
                active_until[(i, "quality_failure")] = t + d
            if (not is_m[i]) and active_until.get((i, "api_shortage"), -1) < t and rng.random() < 1 - math.exp(-haz_a[i]) and inh:
                q = E1["api_shortage"]; d = dur(q["dur"], Qt[i])
                add_event(dict(type="api_shortage", category="supply", tier="api_supplier", node=n["node_id"], start=s0, end=s0 + d,
                               floor=sev(q["floor"], Qt[i]), theta_down=float(rng.uniform(*q["theta_down"])),
                               theta_up=float(rng.uniform(*q["theta_up"])), v2_pathway="health_hazard"))
                active_until[(i, "api_shortage")] = t + d
            # CAPA after a failure ends: quality system and equipment improve
            if active_until.get((i, "quality_failure"), -2) == t or active_until.get((i, "api_shortage"), -2) == t:
                SQ[i] = 0.0; Q[i] -= 0.5; E[i] -= 0.8
            # ---- regulatory pathway: inspections
            if is_m[i] and rng.random() < INSPECT_RATE / 365 * math.exp(0.3 * Qt[i]):
                nf = int(rng.poisson(math.exp(0.3 + 0.9 * Qt[i])))
                cls = "OAI" if nf >= 5 else ("VAI" if nf >= 2 else "NAI")
                rec = dict(node=i, day=t, findings=nf, cls=cls, action_day=None)
                p_act = RATE_CAL["regulatory_oai_action"] * _sig(-1.0 + 0.8 * Qt[i] + 0.5 * U[i]) if cls == "OAI" else (0.04 if cls == "VAI" else 0.0)
                if rng.random() < p_act:
                    rec["action_day"] = t + int(np.clip(rng.lognormal(math.log(90), 0.6), 20, 300))
                    pending_reg.append((rec["action_day"], i, rec))
                chain["inspections"].append(rec)
            if is_m[i] and rng.random() < years_rate(UNWARNED_REG) * math.exp(0.5 * Qt[i] + 0.5 * U[i]):
                pending_reg.append((t, i, dict(node=i, day=t, findings=None, cls="unwarned", action_day=t)))
        for (d0, i, rec) in [x for x in pending_reg if x[0] == t]:
            if inh and active_until.get((i, "regulatory_action"), -1) < t:
                r = E1["regulatory_action"]; d = dur(r["dur"], H["Q"][i, t])
                rec["event"] = add_event(dict(type="regulatory_action", category="supply", tier="manufacturer", node=nodes[i]["node_id"],
                               start=s0, end=s0 + d, floor=sev(r["floor"], H["Q"][i, t]),
                               theta_down=float(rng.uniform(*r["theta_down"])), theta_up=float(rng.uniform(*r["theta_up"])),
                               v2_pathway="inspection" if rec["cls"] != "unwarned" else "unwarned"))
                active_until[(i, "regulatory_action")] = t + d
        pending_reg = [x for x in pending_reg if x[0] != t]
        # ---- storms (forecasted) and unforecast quakes
        for s in storm_by_day.get(t, []):
            chain["storms"].append(s)
            if s["hit"] and inh:
                nd = E1["natural_disaster"]
                s["event"] = add_event(dict(type="natural_disaster", category="supply", tier="region", node=f"REGION-{s['region']}",
                               start=s0, end=s0 + int(_logu_q(nd["dur"], rng.random())), floor=sev(nd["floor"], 0),
                               theta_down=float(rng.uniform(*nd["theta_down"])), theta_up=float(rng.uniform(*nd["theta_up"])),
                               v2_pathway="forecast_storm"))
        if inh:
            for r in regions:
                if rng.random() < years_rate(QUAKE_RATE):
                    nd = E1["natural_disaster"]
                    add_event(dict(type="natural_disaster", category="supply", tier="region", node=f"REGION-{r}", start=s0,
                                   end=s0 + int(_logu_q(nd["dur"], rng.random())), floor=sev(nd["floor"], 0),
                                   theta_down=float(rng.uniform(*nd["theta_down"])), theta_up=float(rng.uniform(*nd["theta_up"])),
                                   v2_pathway="unforecast"))
        # ---- port congestion (forecasted, propagates to exposed sites with own delay/severity)
        for s in port_by_day.get(t, []):
            chain["ports"].append(s)
            if s["hit"]:
                g = E1["logistics_disruption"]
                for i in range(nN):
                    if is_m[i] and nodes[i]["region"] == s["region"] and rng.random() < 0.85:
                        st = s0 + int(rng.integers(0, 8))
                        if 0 <= st < T and active_until.get((i, "logistics"), -1) < BURN + st:
                            d = int(_logu_q(g["dur"], rng.random()))
                            s.setdefault("events", []).append(add_event(dict(type="logistics_disruption", category="supply", tier="lane", node=nodes[i]["node_id"],
                                           start=st, end=st + d, lt_mult=float(rng.uniform(*g["lt_mult"])),
                                           loss=float(rng.uniform(*g["loss"])), v2_pathway="forecast_port")))
                            active_until[(i, "logistics")] = BURN + st + d
        if inh:
            for i in np.where(is_m)[0]:
                if active_until.get((i, "logistics"), -1) < t and rng.random() < years_rate(SUDDEN_LOGI) * math.exp(0.4 * U[i] + 0.3 * Lb[i]):
                    g = E1["logistics_disruption"]; d = int(_logu_q(g["dur"], rng.random()))
                    add_event(dict(type="logistics_disruption", category="supply", tier="lane", node=nodes[i]["node_id"], start=s0,
                                   end=s0 + d, lt_mult=float(rng.uniform(*g["lt_mult"])), loss=float(rng.uniform(*g["loss"])),
                                   v2_pathway="unforecast"))
                    active_until[(i, "logistics")] = t + d
        # ---- discontinuation: business decision driven by parent financial stress; announced in advance
        if inh:
            for L in LK:
                if active_until.get(("link", L["link_id"]), -1) >= 0:
                    continue
                m = L["mfr"]
                lam = years_rate(E1["discontinuation"]["rate"] * RATE_CAL["discontinuation"]) * math.exp(BETA_D["F"] * Ft[m] + BETA_D["U"] * U[m]) / nm["d"]
                if rng.random() < lam:
                    notice = int(rng.uniform(*E1["discontinuation"]["notice"]))
                    st = s0 + notice                 # decision now, stop after the notice period
                    active_until[("link", L["link_id"])] = 1
                    if st < T:
                        add_event(dict(type="discontinuation", category="supply", tier="product_line", node=f"LINK-{L['link_id']}",
                                       start=st, end=None, notice_days=notice, decision_day=s0, v2_pathway="financial"))
        # financial distress episodes (for warnings): upward crossing of 1.5 by parent stress
        # (hysteresis: re-armed only after stress falls back below 0.75, so jitter does not re-trigger)
        fnow = F + SF
        up = (fnow > 1.5) & armed
        for p in np.where(up)[0]:
            chain["distress"].append(dict(parent=int(p), day=t))
        armed = (armed & ~up) | (fnow < 0.75)

    keep = [e for e in sc["events"] if e["category"] != "supply"]
    allev = [dict(e, v2_pathway="v1_schedule") for e in keep] + events
    allev.sort(key=lambda e: (e["start"], e["type"]))
    for k, e in enumerate(allev):
        e["event_id"] = k
    sc2 = dict(sc); sc2["events"] = allev
    truth = dict(nodes=nodes, parent=parent, regions=regions, H=H, chain=chain, storms=storms, ports=ports, burn=BURN,
                 corridor={r: CORRIDOR[r] for r in regions})
    return sc2, truth
