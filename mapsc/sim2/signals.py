"""
PharmaNet-Disrupt v2 - observable leading / concurrent / lagging evidence with four timestamps.

Every observable record carries
  event_time        when the underlying condition / event occurred (for a forecast or notice: the date it refers to)
  publication_time  when the information became available at its source
  ingestion_time    when the buyer's system received it (feed latency, occasional outages)
  observation_time  when the buyer can first act on it  (>= ingestion_time)
A feature computed for prediction day t may only use records with observation_time <= t (see asof.py).

All days are horizon days (0 = first exported day). History from the last 12 weeks of burn-in is included with
negative days so that day-0 features have a short past.

Hidden fields (never model inputs): table node_health, every column starting with `true_`.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

HIST = 84                    # days of pre-horizon history exported for signals
SRC_DELAY = {                # median publication delay (days) after the underlying event, lognormal sigma 0.7
    "news": 2, "carrier notice": 3, "supplier notification": 8, "FDA recall notice": 20, "FDA enforcement report": 30,
    "trade press": 25, "regulatory news": 12, "government emergency notice": 1, "CDC surveillance report": 14,
}
POST_SOURCES = {             # sources reporting an ACTIVE supply event (overlapping across types on purpose)
    "quality_failure": ["supplier notification", "FDA recall notice", "FDA enforcement report", "news"],
    "regulatory_action": ["FDA enforcement report", "regulatory news", "news", "supplier notification"],
    "api_shortage": ["trade press", "supplier notification", "news"],
    "natural_disaster": ["news", "government emergency notice", "supplier notification"],
    "logistics_disruption": ["carrier notice", "news", "supplier notification"],
    "discontinuation": ["supplier notification", "news"],
}
POST_P = {"quality_failure": 0.5, "regulatory_action": 0.85, "api_shortage": 0.3, "natural_disaster": 0.95,
          "logistics_disruption": 0.35, "discontinuation": 0.3}
INGEST = {"FDA": (0, 1), "news": (0, 1), "carrier": (0, 2), "supplier": (0, 3), "trade": (1, 5), "credit": (0, 2),
          "government": (0, 1), "CDC": (0, 2), "weather": (0, 0), "port": (0, 1), "national": (0, 2), "unverified": (0, 3),
          "internal": (0, 1)}


def _ingest_key(src):
    for k in INGEST:
        if src.lower().startswith(k.lower()):
            return k
    return "supplier"


def alias(node_id, rng):
    """Imperfect entity naming for text (entity-resolution target)."""
    tier, reg, k = node_id.split("-")
    u = rng.random()
    if u < 0.5:
        return node_id
    if u < 0.75:
        return f"{'site' if tier == 'MFR' else 'API maker'} {reg}-{k}"
    if u < 0.9:
        return f"{reg} {'plant' if tier == 'MFR' else 'API facility'} #{int(k)}"
    return f"a {reg}-based {'manufacturer' if tier == 'MFR' else 'API supplier'}"


def make_v2_tables(sid, sc, out, truth, ev_rows, short, rng, knobs):
    T = sc["T"]; B = truth["burn"]
    nm, dm, mm = knobs.get("noise", 1.0), knobs.get("delay", 1.0), knobs.get("missing", 1.0)
    nodes = truth["nodes"]; Hh = truth["H"]; parent = truth["parent"]
    M = sc["manufacturers"]; LK = sc["links"]; P = sc["products"]
    pname = {p["product_id"]: p["name"] for p in P}
    node_ids = [n["node_id"] for n in nodes]
    nid = {n: i for i, n in enumerate(node_ids)}
    cap = np.vstack([out["c_mfr"], out["c_api"]])                            # horizon days, true capacity (hidden)
    rej = out["reject"]                                                       # horizon days, manufacturers
    hz = lambda key, i, a, b: Hh[key][i, B + a:B + b + 1]                     # latent slice in horizon coordinates

    sig, alerts = [], []

    def add_sig(entity, etype, family, name, ev_t, pub, ing, val, parent_id=None):
        obs = ing + int(rng.integers(0, 2))
        sig.append((sid, entity, etype, family, name, int(ev_t), int(pub), int(ing), int(obs), float(val)))

    def ingest(src, pub):
        lo, hi = INGEST[_ingest_key(src)]
        d = pub + int(rng.integers(lo, hi + 1))
        if rng.random() < 0.04 * mm:                                          # feed outage / manual backlog
            d += int(rng.integers(10, 41))
        return d

    def add_alert(src, family, etype, entity, category, status, text, ev_t, pub, ev_id=None, false_alarm=False,
                  prob=None, dup_ok=True):
        if pub >= T or pub < -HIST:
            return
        ing = ingest(src, pub); obs = ing + int(rng.integers(0, 2))
        a = dict(scenario_id=sid, source=src, family=family, entity_type=etype, entity=entity,
                 entity_text=alias(entity, rng) if etype == "supplier" else entity, reported_category=category,
                 status=status, text=text, event_time=int(ev_t), publication_time=int(pub), ingestion_time=int(ing),
                 observation_time=int(obs), forecast_prob=prob, duplicate_of=None,
                 true_event_id=ev_id, true_is_false_alarm=bool(false_alarm))
        alerts.append(a)
        if dup_ok and rng.random() < 0.2:                                     # syndicated / repeated report
            d = dict(a); d["source"] = "news" if src != "news" else "trade press"
            d["publication_time"] = int(pub + rng.integers(1, 11)); d["ingestion_time"] = ingest(d["source"], d["publication_time"])
            d["observation_time"] = d["ingestion_time"] + int(rng.integers(0, 2)); d["duplicate_of"] = len(alerts) - 1
            d["text"] = "[repost] " + a["text"]
            if d["publication_time"] < T:
                alerts.append(d)

    def pdelay(med):
        return int(round(rng.lognormal(math.log(med * dm), 0.7)))

    # ------------------------------------------------------------------ numeric operational signals (weekly)
    weeks = range(-HIST + 6, T, 7)                                            # week-end days
    for i, n in enumerate(nodes):
        if n["tier"] != "manufacturer":
            continue
        for w in weeks:
            a = w - 6
            E, Lb, Cp, Q, F = (hz(k, i, a, w).mean() for k in ("E", "Lb", "Cp", "Q", "F"))
            c = cap[i, max(a, 0):w + 1].mean() if w >= 0 else 1.0
            relu = lambda x: max(x, 0.0)
            if rng.random() > 0.05 * mm:   # buyer-computed from its own receipts: published at week end
                add_sig(n["node_id"], "supplier", "operational", "otif_rate", w, w, w + int(rng.integers(0, 2)),
                        np.clip(0.96 - 0.012 * relu(E) - 0.010 * relu(Lb) - 0.010 * relu(Cp) - 0.35 * (1 - c) + rng.normal(0, 0.02 * nm), 0, 1))
                add_sig(n["node_id"], "supplier", "operational", "lead_time_dev_days", w, w, w + int(rng.integers(0, 2)),
                        0.35 * E + 0.3 * Lb + 0.3 * Cp + 6 * (1 - c) + rng.normal(0, 1.2 * nm))
                add_sig(n["node_id"], "supplier", "operational", "fulfil_cv", w, w, w + int(rng.integers(0, 2)),
                        max(0.0, 0.08 + 0.015 * relu(E + Lb) + 0.2 * (1 - c) + rng.normal(0, 0.025 * nm)))
            if rng.random() > 0.15 * mm:   # supplier-reported: delayed
                pub = w + pdelay(4)
                add_sig(n["node_id"], "supplier", "operational", "responsiveness_days", w, pub, ingest("supplier", pub),
                        math.exp(0.5 + 0.12 * Lb + 0.12 * F + 0.08 * Q + rng.normal(0, 0.35 * nm)))
                add_sig(n["node_id"], "supplier", "operational", "utilisation", w, pub, ingest("supplier", pub),
                        np.clip(0.78 + 0.05 * Cp + 0.02 * E - 0.3 * (1 - c) + rng.normal(0, 0.04 * nm), 0, 1.2))

    # ------------------------------------------------------------------ quality / financial / regional (monthly)
    months = range(-HIST + 27, T, 30)
    for i, n in enumerate(nodes):
        is_m = n["tier"] == "manufacturer"
        qcl = [L["qc_days"] for L in LK if L["mfr"] == n["k"]] if is_m else []
        qc_days = float(np.mean(qcl)) if qcl else 14.0
        for me in months:
            a = me - 29
            Q, E, F = (hz(k, i, a, me).mean() for k in ("Q", "E", "F"))
            miss = (0.10 if is_m else 0.35) * mm
            if rng.random() > miss:                                           # supplier quality agreement report
                pub = me + pdelay(10); ing = ingest("supplier", pub)
                nb = int(rng.integers(10, 41))
                true_rej = rej[n["k"], max(a, 0):me + 1].mean() if (is_m and me >= 0) else 0.0
                p = 1 / (1 + math.exp(-(-4.2 + 0.7 * Q + 0.25 * E))) + true_rej
                add_sig(n["node_id"], "supplier", "quality", "batch_reject_rate", me, pub, ing, rng.binomial(nb, min(p, 1.0)) / nb)
                add_sig(n["node_id"], "supplier", "quality", "deviations", me, pub, ing, rng.poisson(math.exp(0.4 + 0.55 * Q)))
                add_sig(n["node_id"], "supplier", "quality", "open_investigations", me, pub, ing, rng.poisson(math.exp(-0.2 + 0.6 * Q)))
                if is_m:
                    add_sig(n["node_id"], "supplier", "quality", "release_delay_days", me, pub, ing,
                            qc_days * (1 + 0.12 * max(Q, 0)) + rng.normal(0, 1.5 * nm))
            if rng.random() > 0.05 * mm:                                      # credit agency (parent level)
                pub = me + int(rng.integers(1, 16)); ing = ingest("credit", pub)
                add_sig(n["node_id"], "supplier", "financial", "credit_risk_score", me, pub, ing, 50 + 12 * F + rng.normal(0, 6 * nm))
            if is_m and rng.random() > 0.05 * mm:                             # buyer AP data on supplier invoices/terms
                add_sig(n["node_id"], "supplier", "financial", "payment_terms_stress_days", me, me + 2, me + 3,
                        max(0.0, 4 + 5 * F + rng.normal(0, 4 * nm)))
    for r in truth["regions"]:
        i0 = next(i for i, n in enumerate(nodes) if n["region"] == r)
        for me in months:
            G = hz("G", i0, me - 29, me).mean()
            add_sig(f"REGION-{r}", "region", "external", "trade_risk_index", me, me + 5, me + 6, 50 + 10 * G + rng.normal(0, 5 * nm))

    # ------------------------------------------------------------------ regulatory chain (leading, uncertain)
    for rec in truth["chain"]["inspections"]:
        if rec["cls"] == "unwarned":
            continue
        d = rec["day"] - B; node = node_ids[rec["node"]]
        ev = rec.get("event"); eid = ev["event_id"] if ev else None
        if rec["cls"] in ("VAI", "OAI") and rng.random() < 0.5:
            add_alert("FDA Form 483", "regulatory", "supplier", node, "inspection_findings", "emerging",
                      f"[FDA Form 483] Inspection of {{e}} resulted in {rec['findings']} observations.", d, d + int(rng.integers(15, 91)), eid)
        if rec["cls"] == "OAI" and rng.random() < 0.85:
            add_alert("FDA warning letter", "regulatory", "supplier", node, "warning_letter", "emerging",
                      "[FDA warning letter] CGMP violations at {e}; corrective actions required.", d, d + int(rng.integers(40, 151)), eid)
        if rec["cls"] == "VAI" and rng.random() < 0.3:
            add_alert("supplier notification", "regulatory", "supplier", node, "corrective_action", "emerging",
                      "[supplier notification] {e} has initiated corrective and preventive actions after inspection.", d, d + pdelay(20), eid)
        if rec["cls"] == "NAI" and rng.random() < 0.3:
            add_alert("regulatory news", "regulatory", "supplier", node, "inspection_closed", "resolved",
                      "[regulatory news] Inspection at {e} closed with no action indicated.", d, d + pdelay(30), None)
    for dv in truth["chain"]["deviations"]:
        d = dv["day"] - B
        if dv["amp"] > 1.5 and nodes[dv["node"]]["tier"] == "manufacturer" and rng.random() < 0.4:
            add_alert("supplier notification", "quality", "supplier", node_ids[dv["node"]], "quality_deviation", "emerging",
                      "[supplier notification] {e} reports a batch deviation under investigation.", d, d + pdelay(10))
            if rng.random() < 0.5:
                add_alert("supplier notification", "quality", "supplier", node_ids[dv["node"]], "investigation_closed", "resolved",
                          "[supplier notification] Investigation at {e} closed; batches released.", d, d + pdelay(60))
    for ds in truth["chain"]["distress"]:
        d = ds["day"] - B
        for i in np.where(parent == ds["parent"])[0][:1]:
            if rng.random() < 0.6:
                add_alert("credit agency", "financial", "supplier", node_ids[i], "financial_distress", "emerging",
                          "[credit agency] Rating outlook for the parent company of {e} revised to negative.", d, d + int(rng.integers(5, 31)))
    # ------------------------------------------------------------------ external forecasts (revised, often cancelled)
    for s in truth["storms"]:
        d = s["day"] - B; ev = s.get("event"); eid = ev["event_id"] if ev else None
        issue = d - s["lead"]; f0 = float(np.clip(s["p"] + rng.normal(0, 0.15), 0.05, 0.95))
        add_alert("weather service", "external", "region", s["region"], "storm_forecast", "forecast",
                  f"[weather service] Severe storm watch for region {s['region']}: {round(f0 * 100)}% chance of landfall.", d, issue, eid, prob=f0, dup_ok=False)
        mid = issue + max(1, s["lead"] // 2)
        f1 = float(np.clip(0.5 * f0 + 0.5 * (0.8 if s["hit"] else 0.15) + rng.normal(0, 0.12), 0.02, 0.98))
        add_alert("weather service", "external", "region", s["region"], "storm_forecast", "revised",
                  f"[weather service] Updated storm track for region {s['region']}: {round(f1 * 100)}% chance of landfall.", d, mid, eid, prob=f1, dup_ok=False)
        if not s["hit"]:
            add_alert("weather service", "external", "region", s["region"], "storm_forecast", "cancelled",
                      f"[weather service] Storm warning for region {s['region']} cancelled; system changed direction.", d, d, None, prob=0.0, dup_ok=False)
    for s in truth["ports"]:
        d = s["day"] - B; evs = s.get("events", []); eid = evs[0]["event_id"] if evs else None
        issue = d - s["lead"]; f0 = float(np.clip(s["p"] + rng.normal(0, 0.15), 0.05, 0.95))
        add_alert("port authority", "external", "corridor", s["corridor"], "port_congestion_forecast", "forecast",
                  f"[port authority] Congestion expected at {s['corridor']}; {round(f0 * 100)}% risk of multi-week delays.", d, issue, eid, prob=f0, dup_ok=False)
        if not s["hit"]:
            add_alert("port authority", "external", "corridor", s["corridor"], "port_congestion_forecast", "cancelled",
                      f"[port authority] Congestion at {s['corridor']} cleared without significant delays.", d, d + int(rng.integers(0, 5)), None, prob=0.0, dup_ok=False)
    # ------------------------------------------------------------------ planned notices + post-onset reports
    for r in ev_rows:
        typ = r["event_type"]; s = r["start_day"]
        if typ == "discontinuation":
            l = int(r["root_node"].split("-")[1]); mfr = node_ids[LK[l]["mfr"]]
            if rng.random() < 0.8:
                add_alert(str(rng.choice(["FDA discontinuation notice", "supplier notification"])), "planned", "supplier", mfr,
                          "discontinuation_notice", "planned",
                          f"[notice] {{e}} will discontinue {pname[LK[l]['product']]}.", s, s - (r["notice_days"] or 0), r["event_id"])
        elif typ == "planned_maintenance" and rng.random() < 0.4:
            add_alert("supplier notification", "planned", "supplier", r["root_node"], "planned_shutdown", "planned",
                      "[supplier notification] {e} plans a scheduled maintenance shutdown.", s, s - int(rng.integers(10, 41)), r["event_id"])
        elif typ == "demand_surge" and rng.random() < 0.65:
            cls = r["root_node"].replace("CLASS-", "")
            add_alert("CDC surveillance report", "demand", "therapeutic_class", cls, "demand_increase", "active",
                      f"[CDC surveillance report] Elevated {cls.replace('_', ' ')} utilisation reported.", s, s + pdelay(14), r["event_id"])
        if r["category"] == "supply" and typ in POST_P and rng.random() < POST_P[typ]:
            src = str(rng.choice(POST_SOURCES[typ])); hit = __import__("json").loads(r["hit_nodes"])
            ent, et = (hit[0], "supplier") if (hit and r["tier"] != "region") else (r["root_node"].replace("REGION-", ""), "region")
            cause = typ if rng.random() > 0.25 else "unknown"
            add_alert(src, "event_report", et, ent, cause, "active",
                      f"[{src}] Supply from {{e}} affected ({cause.replace('_', ' ')}).", s, s + pdelay(SRC_DELAY[src]), r["event_id"])
    # ------------------------------------------------------------------ causal allocation notices + shortage listings
    lnk = out["link"]
    for l, L in enumerate(LK):
        o = lnk["orders"][l]; b = lnk["backlog"][l]
        mean_o = np.maximum(np.cumsum(o) / np.arange(1, T + 1), 1e-9)          # expanding (past-only) mean
        cond = (b / mean_o) > 21
        run = np.convolve(cond.astype(float), np.ones(14), mode="full")[:T] / 14 > 0.5   # trailing window
        starts = np.where(run & ~np.concatenate([[False], run[:-1]]))[0]
        for a in starts:
            if rng.random() < 0.6:
                add_alert("supplier allocation notice", "operational", "supplier", node_ids[L["mfr"]], "allocation", "active",
                          f"[supplier allocation notice] {{e}} has placed {pname[L['product']]} on allocation.", a, a + int(rng.integers(0, 10)))
    for p in range(len(P)):
        sm = np.convolve(short[p].astype(float), np.ones(14), mode="full")[:T] / 14 > 0.4
        starts = np.where(sm & ~np.concatenate([[False], sm[:-1]]))[0]
        for a in starts:
            if rng.random() < 0.7:
                add_alert("national shortage list", "lagging", "product", pname[p], "shortage_listing", "active",
                          f"[national shortage list] {pname[p]} added to the drug shortage list.", a, a + int(rng.integers(7, 21)))
    # ------------------------------------------------------------------ decoys: rumours / false warnings
    for _ in range(rng.poisson(2.0 * T / 365)):
        node = str(rng.choice(node_ids)); d = int(rng.integers(-HIST, T))
        cat = str(rng.choice(["quality_deviation", "financial_distress", "warning_letter", "api_constraint"]))
        add_alert("unverified report", "rumour", "supplier", node, cat, "emerging",
                  f"[unverified report] Possible {cat.replace('_', ' ')} at {{e}}.", d, d, None, false_alarm=True)
    for i, a in enumerate(alerts):
        a["text"] = a["text"].replace("{e}", a["entity_text"])
    al = pd.DataFrame(alerts)
    if len(al):
        al = al.sort_values(["publication_time"], kind="stable").reset_index().rename(columns={"index": "orig"})
        remap = dict(zip(al.orig, range(len(al))))
        al["duplicate_of"] = al.duplicate_of.map(lambda x: None if x is None or x != x else remap.get(int(x)))
        al = al.drop(columns="orig"); al.insert(1, "alert_id", np.arange(len(al)))
    sig_df = pd.DataFrame(sig, columns=["scenario_id", "entity", "entity_type", "family", "signal", "event_time",
                                        "publication_time", "ingestion_time", "observation_time", "value"])
    # ------------------------------------------------------------------ hidden health ground truth (horizon days)
    sl = slice(B, B + T)
    health = pd.DataFrame({"scenario_id": np.repeat(sid, len(nodes) * T),
                           "node_id": np.repeat(node_ids, T), "day": np.tile(np.arange(T, dtype=np.int16), len(nodes)),
                           **{f"true_{k}": Hh[k][:, sl].astype(np.float32).ravel() for k in ("Q", "E", "Lb", "F", "G", "U", "Cp")},
                           "true_hazard": Hh["haz_total"][:, sl].astype(np.float32).ravel()})
    nodes_v2 = [dict(scenario_id=sid, node_id=n["node_id"], tier=n["tier"], region=n["region"],
                     parent_id=f"{sid}-PARENT-{int(parent[i])}", corridor=truth["corridor"][n["region"]],
                     n_links=sum(1 for L in LK if n["tier"] == "manufacturer" and L["mfr"] == n["k"]))
                for i, n in enumerate(nodes)]
    deps = []
    for x in sc["mfr_molecule"]:
        deps.append(dict(scenario_id=sid, src=node_ids[len(M) + x["api_node"]], dst=node_ids[x["mfr"]], relation="supplies_api",
                         detail=f"molecule-{x['molecule']}"))
    for L in LK:
        deps.append(dict(scenario_id=sid, src=node_ids[L["mfr"]], dst=f"PRODUCT-{L['product']}", relation="makes_product",
                         detail=f"link-{L['link_id']}"))
    for i, n in enumerate(nodes):
        deps.append(dict(scenario_id=sid, src=n["node_id"], dst=f"{sid}-PARENT-{int(parent[i])}", relation="owned_by", detail=""))
        deps.append(dict(scenario_id=sid, src=n["node_id"], dst=truth["corridor"][n["region"]], relation="ships_via", detail=""))
    return dict(signals=sig_df, alerts_v2=al, node_health=health, nodes_v2=nodes_v2, dependencies=deps)
