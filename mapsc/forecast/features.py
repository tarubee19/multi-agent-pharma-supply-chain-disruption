"""
Phase 3 - as-of feature construction for supplier-disruption forecasting (PharmaNet-Disrupt v2).

    F = build_features(tables, node_index, days)

tables      dict of OBSERVABLE tables for one split (or one scenario): signals, alerts_v2, nodes_v2, nodes,
            dependencies, links, products. Hidden columns are dropped on entry.
node_index  DataFrame [scenario_id, node_id] - row order of the output (g-major, then day)
days        1-D int array of prediction days (same for every node)

Availability rule: a record contributes to the features of day t only if observation_time <= t. Every trailing
window (t-W, t] is defined on observation_time, so it is fully observed at t. Within-feature normalisation uses
only the node's own earlier observations. No statistic uses the full 730-day series.
The SAME function serves batch training (all weekly days) and single-day prediction (Phase 4).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..sim2.asof import ALERT_COLS, SIGNAL_COLS, is_hidden

NUM_SIGNALS = {"otif_rate": "operational", "lead_time_dev_days": "operational", "fulfil_cv": "operational",
               "responsiveness_days": "operational", "utilisation": "operational",
               "batch_reject_rate": "quality", "deviations": "quality", "open_investigations": "quality",
               "release_delay_days": "quality", "credit_risk_score": "financial", "payment_terms_stress_days": "financial"}
SIG_STATS = ["last", "age", "z", "d30", "mean30", "mean90", "n90", "trend", "never"]
ALERT_GROUPS = {"warning_letter": ["warning_letter"], "form483": ["inspection_findings"], "capa": ["corrective_action"],
                "qdev": ["quality_deviation"], "distress": ["financial_distress"], "disc_notice": ["discontinuation_notice"],
                "planned": ["planned_shutdown"], "allocation": ["allocation"], "resolved": ["investigation_closed", "inspection_closed"]}
LEADING = ["warning_letter", "inspection_findings", "corrective_action", "quality_deviation", "financial_distress",
           "discontinuation_notice"]
CATEGORICAL = ["tier", "region"]
_RES = [(re.compile(r"^(MFR|API)-([A-Z]{2})-(\d+)$"), lambda m: (f"{m[1]}-{m[2]}-{int(m[3]):02d}", 1.0)),
        (re.compile(r"^site ([A-Z]{2})-(\d+)$"), lambda m: (f"MFR-{m[1]}-{int(m[2]):02d}", 1.0)),
        (re.compile(r"^API maker ([A-Z]{2})-(\d+)$"), lambda m: (f"API-{m[1]}-{int(m[2]):02d}", 1.0)),
        (re.compile(r"^([A-Z]{2}) plant #(\d+)$"), lambda m: (f"MFR-{m[1]}-{int(m[2]):02d}", 0.9)),
        (re.compile(r"^([A-Z]{2}) API facility #(\d+)$"), lambda m: (f"API-{m[1]}-{int(m[2]):02d}", 0.9))]
_VAGUE = re.compile(r"^a ([A-Z]{2})-based")


def resolve(text: str):
    """Deterministic entity resolution from alert text -> (node_id | None, confidence, region | None)."""
    for rx, f in _RES:
        m = rx.match(text)
        if m:
            nid, c = f(m)
            return nid, c, nid.split("-")[1]
    m = _VAGUE.match(text)
    return (None, 0.0, m[1]) if m else (None, 0.0, None)


def observable_tables(tables: dict) -> dict:
    out = {}
    for k, df in tables.items():
        keep = [c for c in df.columns if not is_hidden(c)]
        if k == "signals":
            keep = [c for c in SIGNAL_COLS if c in df.columns]
        if k == "alerts_v2":
            keep = [c for c in ALERT_COLS if c in df.columns]
        if k == "nodes":
            keep = ["scenario_id", "node_id", "tier", "region", "headroom"]       # declared spare capacity only
        out[k] = df[keep]
    return out


def _wcount(obs, days, W):
    return np.searchsorted(obs, days, "right") - np.searchsorted(obs, days - W, "right")


# ----------------------------------------------------------------------------- numeric signals
def _numeric(sig, key, G, days):
    D = len(days)
    F = {f"{s}__{st}": np.full((G, D), np.nan, np.float32) for s in NUM_SIGNALS for st in SIG_STATS}
    for s in NUM_SIGNALS:
        F[f"{s}__never"][:] = 1.0
        F[f"{s}__n90"][:] = 0.0
    s = sig[sig.signal.isin(NUM_SIGNALS) & (sig.entity_type == "supplier")]
    g = np.array([key.get(x, -1) for x in zip(s.scenario_id, s.entity)])
    s = s.assign(g=g)[g >= 0].sort_values(["g", "signal", "observation_time", "publication_time"], kind="stable")
    gg = s.g.to_numpy(); nm = s.signal.to_numpy(); ot = s.observation_time.to_numpy(); v = s.value.to_numpy(np.float64)
    et = s.event_time.to_numpy()
    brk = np.flatnonzero((gg[1:] != gg[:-1]) | (nm[1:] != nm[:-1])) + 1
    for a, b in zip(np.r_[0, brk], np.r_[brk, len(gg)]):
        gi, name = gg[a], nm[a]
        o, x, e = ot[a:b], v[a:b], et[a:b]
        c1 = np.r_[0.0, np.cumsum(x)]; c2 = np.r_[0.0, np.cumsum(x * x)]
        idx = np.searchsorted(o, days, "right"); k = idx - 1; has = idx > 0
        kk = np.maximum(k, 0)
        last = np.where(has, x[kk], np.nan)
        n_prev = k.astype(float)
        mp = np.where(n_prev >= 3, c1[kk] / np.maximum(n_prev, 1), np.nan)
        vp = np.where(n_prev >= 3, c2[kk] / np.maximum(n_prev, 1) - mp ** 2, np.nan)
        sd = np.sqrt(np.maximum(vp, 0)); sd = np.where(sd > 1e-9, sd, np.nan)
        i30 = np.searchsorted(o, days - 30, "right")
        v30 = np.where(i30 > 0, x[np.maximum(i30 - 1, 0)], np.nan)
        n30 = idx - i30; i90 = np.searchsorted(o, days - 90, "right"); n90 = idx - i90
        m30 = np.where(n30 > 0, (c1[idx] - c1[i30]) / np.maximum(n30, 1), np.nan)
        m90 = np.where(n90 > 0, (c1[idx] - c1[i90]) / np.maximum(n90, 1), np.nan)
        nold = i30 - i90
        mold = np.where(nold > 0, (c1[i30] - c1[i90]) / np.maximum(nold, 1), np.nan)
        F[f"{name}__last"][gi] = last
        F[f"{name}__age"][gi] = np.where(has, days - e[kk], np.nan)
        F[f"{name}__z"][gi] = (last - mp) / sd
        F[f"{name}__d30"][gi] = last - v30
        F[f"{name}__mean30"][gi] = m30
        F[f"{name}__mean90"][gi] = m90
        F[f"{name}__n90"][gi] = n90
        F[f"{name}__trend"][gi] = m30 - mold
        F[f"{name}__never"][gi] = (~has).astype(np.float32)
    return F


def _region_index(sig, nodes, days):
    """trade_risk_index per (scenario, region) -> broadcast to nodes."""
    D = len(days); G = len(nodes)
    out = {k: np.full((G, D), np.nan, np.float32) for k in ("ext_trade_risk__last", "ext_trade_risk__d90", "ext_trade_risk__age")}
    s = sig[sig.signal == "trade_risk_index"].sort_values(["scenario_id", "entity", "observation_time"], kind="stable")
    rows = {}
    for (sid, ent), g in s.groupby(["scenario_id", "entity"], sort=False):
        o = g.observation_time.to_numpy(); x = g.value.to_numpy(); e = g.event_time.to_numpy()
        idx = np.searchsorted(o, days, "right"); has = idx > 0; kk = np.maximum(idx - 1, 0)
        i90 = np.searchsorted(o, days - 90, "right")
        rows[(sid, ent.replace("REGION-", ""))] = (np.where(has, x[kk], np.nan), np.where((i90 > 0) & has, x[kk] - x[np.maximum(i90 - 1, 0)], np.nan),
                                                   np.where(has, days - e[kk], np.nan))
    for gi, (sid, reg) in enumerate(zip(nodes.scenario_id, nodes.region)):
        r = rows.get((sid, reg))
        if r is not None:
            out["ext_trade_risk__last"][gi], out["ext_trade_risk__d90"][gi], out["ext_trade_risk__age"][gi] = r
    return out


# ----------------------------------------------------------------------------- forecasts
def _forecasts(al, nodes, days):
    D = len(days); G = len(nodes)
    out = {f"ext_{k}__{s}": np.zeros((G, D), np.float32) for k in ("storm", "port")
           for s in ("prob", "n_open", "age", "revisions", "cancelled30")}
    for k in ("storm", "port"):
        out[f"ext_{k}__age"][:] = np.nan
    f = al[al.reported_category.isin(["storm_forecast", "port_congestion_forecast"])]
    per = {}
    for (sid, ent, cat), g in f.groupby(["scenario_id", "entity", "reported_category"], sort=False):
        kind = "storm" if cat == "storm_forecast" else "port"
        prob = np.zeros(D); nopen = np.zeros(D); age = np.full(D, np.nan); rev = np.zeros(D)
        canc = g[g.status == "cancelled"].observation_time.sort_values().to_numpy()
        c30 = _wcount(canc, days, 30)
        for evt, th in g.groupby("event_time"):
            th = th.sort_values(["observation_time", "publication_time"], kind="stable")
            o = th.observation_time.to_numpy(); st = th.status.to_numpy(); p = th.forecast_prob.fillna(0).to_numpy()
            idx = np.searchsorted(o, days, "right"); kk = np.maximum(idx - 1, 0)
            openm = (idx > 0) & (days <= evt) & (st[kk] != "cancelled")
            pp = np.where(openm, p[kk], 0.0)
            better = pp > prob
            age = np.where(better, days - o[kk], age); rev = np.where(better, idx - 1, rev)
            prob = np.maximum(prob, pp); nopen += openm
        per[(sid, kind, ent)] = (prob, nopen, age, rev, c30)
    for gi, (sid, reg, cor) in enumerate(zip(nodes.scenario_id, nodes.region, nodes.corridor)):
        for kind, ent in (("storm", reg), ("port", cor)):
            r = per.get((sid, kind, ent))
            if r is not None:
                for name, arr in zip(("prob", "n_open", "age", "revisions", "cancelled30"), r):
                    out[f"ext_{kind}__{name}"][gi] = arr
    return out


# ----------------------------------------------------------------------------- structured alerts
def _alerts(al, key, nodes, days):
    D = len(days); G = len(nodes)
    out = {}
    for gname in ALERT_GROUPS:
        out[f"al_{gname}__n30"] = np.zeros((G, D), np.float32); out[f"al_{gname}__n180"] = np.zeros((G, D), np.float32)
    for k in ("al_rumour__n30", "al_rumour__n180", "al_eventrep__n30", "al_eventrep__n180", "al_sources__n90", "al_dups__n90",
              "al_res_conf__mean180", "al_region_vague__n30", "al_region_eventrep__n30"):
        out[k] = np.zeros((G, D), np.float32)
    out["al_days_since_leading"] = np.full((G, D), 365.0, np.float32)
    sup = al[al.entity_type == "supplier"]
    res = [resolve(t) for t in sup.entity_text]
    sup = sup.assign(rnode=[r[0] for r in res], rconf=[r[1] for r in res], rreg=[r[2] for r in res])
    nod = sup[sup.rnode.notna()]
    g = np.array([key.get(x, -1) for x in zip(nod.scenario_id, nod.rnode)])
    nod = nod.assign(g=g)[g >= 0]
    for gi, a in nod.groupby("g", sort=False):
        uniq = a[a.duplicate_of.isna()]
        for gname, cats in ALERT_GROUPS.items():
            o = np.sort(uniq[uniq.reported_category.isin(cats) & (uniq.source != "unverified report")].observation_time.to_numpy())
            out[f"al_{gname}__n30"][gi] = _wcount(o, days, 30); out[f"al_{gname}__n180"][gi] = _wcount(o, days, 180)
        o = np.sort(uniq[uniq.source == "unverified report"].observation_time.to_numpy())
        out["al_rumour__n30"][gi] = _wcount(o, days, 30); out["al_rumour__n180"][gi] = _wcount(o, days, 180)
        o = np.sort(uniq[uniq.family == "event_report"].observation_time.to_numpy())
        out["al_eventrep__n30"][gi] = _wcount(o, days, 30); out["al_eventrep__n180"][gi] = _wcount(o, days, 180)
        o = np.sort(a[a.duplicate_of.notna()].observation_time.to_numpy()); out["al_dups__n90"][gi] = _wcount(o, days, 90)
        lead = np.sort(uniq[uniq.reported_category.isin(LEADING) & (uniq.source != "unverified report")].observation_time.to_numpy())
        if len(lead):
            idx = np.searchsorted(lead, days, "right")
            out["al_days_since_leading"][gi] = np.where(idx > 0, np.minimum(days - lead[np.maximum(idx - 1, 0)], 365), 365)
        # distinct sources and mean resolution confidence in trailing windows (small loops: few alerts per node)
        ou = uniq.observation_time.to_numpy(); su = uniq.source.to_numpy(); cu = uniq.rconf.to_numpy()
        for j, t in enumerate(days):
            m90 = (ou <= t) & (ou > t - 90)
            out["al_sources__n90"][gi, j] = len(set(su[m90]))
            m180 = (ou <= t) & (ou > t - 180)
            out["al_res_conf__mean180"][gi, j] = cu[m180].mean() if m180.any() else 0.0
    # region-level: vague supplier alerts and region event reports
    vag = sup[sup.rnode.isna() & sup.rreg.notna() & sup.duplicate_of.isna()]
    rep = al[(al.entity_type == "region") & (al.family == "event_report") & al.duplicate_of.isna()]
    vmap = {k: np.sort(g.observation_time.to_numpy()) for k, g in vag.groupby(["scenario_id", "rreg"])}
    rmap = {k: np.sort(g.observation_time.to_numpy()) for k, g in rep.groupby(["scenario_id", "entity"])}
    for gi, (sid, reg) in enumerate(zip(nodes.scenario_id, nodes.region)):
        if (sid, reg) in vmap:
            out["al_region_vague__n30"][gi] = _wcount(vmap[(sid, reg)], days, 30)
        if (sid, reg) in rmap:
            out["al_region_eventrep__n30"][gi] = _wcount(rmap[(sid, reg)], days, 30)
    return out


# ----------------------------------------------------------------------------- static network
def _network(t, nodes):
    nv = t["nodes_v2"].set_index(["scenario_id", "node_id"])
    hd = t["nodes"].set_index(["scenario_id", "node_id"]).headroom
    lk = t["links"]; pr = t["products"].set_index(["scenario_id", "product_id"])
    lk = lk.assign(sterile=pr.loc[list(zip(lk.scenario_id, lk.product_id))].dosage_form.isin(["sterile_injectable", "biologic"]).to_numpy())
    nsrc = lk.groupby(["scenario_id", "product_id"]).link_id.transform("count")
    lk = lk.assign(single=(nsrc == 1).to_numpy())
    by_m = lk.groupby(["scenario_id", "manufacturer"]).agg(n_links=("link_id", "size"), n_part=("api_supplier", "nunique"),
                                                         n_single=("single", "sum"), sterile=("sterile", "mean"))
    by_a = lk.groupby(["scenario_id", "api_supplier"]).agg(n_links=("link_id", "size"), n_part=("manufacturer", "nunique"),
                                                        n_single=("single", "sum"), sterile=("sterile", "mean"))
    par = t["nodes_v2"].groupby(["scenario_id", "parent_id"]).node_id.transform("count") - 1
    sis = dict(zip(zip(t["nodes_v2"].scenario_id, t["nodes_v2"].node_id), par))
    reg = t["nodes_v2"].groupby(["scenario_id", "region"]).node_id.transform("count") - 1
    regc = dict(zip(zip(t["nodes_v2"].scenario_id, t["nodes_v2"].node_id), reg))
    rows = []
    for sid, nid in zip(nodes.scenario_id, nodes.node_id):
        tier = nv.loc[(sid, nid)].tier
        src = by_m if tier == "manufacturer" else by_a
        r = src.loc[(sid, nid)] if (sid, nid) in src.index else pd.Series(dict(n_links=0, n_part=0, n_single=0, sterile=0.0))
        rows.append(dict(net_is_api=float(tier == "api_supplier"), net_headroom=float(hd.loc[(sid, nid)]),
                         net_n_links=float(r.n_links), net_n_partners=float(r.n_part), net_n_single_source=float(r.n_single),
                         net_sterile_share=float(r.sterile), net_n_sisters=float(sis[(sid, nid)]), net_n_region_nodes=float(regc[(sid, nid)])))
    return pd.DataFrame(rows)


def build_features(tables: dict, node_index: pd.DataFrame, days) -> pd.DataFrame:
    t = observable_tables(tables)
    days = np.asarray(days, np.int64)
    nodes = node_index[["scenario_id", "node_id"]].merge(t["nodes_v2"][["scenario_id", "node_id", "tier", "region", "corridor"]],
                                                         on=["scenario_id", "node_id"], how="left", validate="one_to_one")
    assert nodes.tier.notna().all(), "node identity missing from nodes_v2"
    key = {k: i for i, k in enumerate(zip(nodes.scenario_id, nodes.node_id))}
    G, D = len(nodes), len(days)
    blocks = {}
    blocks.update(_numeric(t["signals"], key, G, days))
    blocks.update(_region_index(t["signals"], nodes, days))
    blocks.update(_forecasts(t["alerts_v2"], nodes, days))
    blocks.update(_alerts(t["alerts_v2"], key, nodes, days))
    net = _network(t, nodes)
    out = pd.DataFrame({k: v.reshape(-1) for k, v in blocks.items()})
    for c in net.columns:
        out[c] = np.repeat(net[c].to_numpy(np.float32), D)
    out.insert(0, "t", np.tile(days, G).astype(np.int16))
    out.insert(0, "region", np.repeat(nodes.region.to_numpy(), D))
    out.insert(0, "tier", np.repeat(nodes.tier.to_numpy(), D))
    out.insert(0, "node_id", np.repeat(nodes.node_id.to_numpy(), D))
    out.insert(0, "scenario_id", np.repeat(nodes.scenario_id.to_numpy(), D))
    return out


KEYS = ["scenario_id", "node_id", "tier", "region", "t"]


def feature_family(name: str) -> str:
    if name in CATEGORICAL or name.startswith("net_"):
        return "network"
    if name.startswith("ext_storm") or name.startswith("ext_port"):
        return "external_forecast"
    if name.startswith("ext_trade"):
        return "external_index"
    if name.startswith("al_"):
        return "alerts"
    return NUM_SIGNALS[name.split("__")[0]]


def feature_dictionary(cols):
    d = []
    for c in cols:
        fam = feature_family(c)
        base, _, stat = c.partition("__")
        src = {"network": "nodes_v2 / nodes.headroom / links / products (static)", "alerts": "alerts_v2 (entity resolved from entity_text)",
               "external_forecast": "alerts_v2 storm/port forecasts", "external_index": "signals trade_risk_index"}.get(fam, f"signals.{base}")
        d.append(dict(feature=c, family=fam, source=src,
                      availability="static, known at t" if fam == "network" else "records with observation_time <= t; windows (t-W, t] on observation_time",
                      transformation=stat or "raw",
                      leakage_risk=("medium: declared headroom also drives the hidden capacity-pressure factor" if c == "net_headroom" else
                                    "low: counts of post-onset reports about PAST events (node is eligible at t)" if "eventrep" in c else "low")))
    return d
