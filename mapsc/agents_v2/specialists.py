"""
Phase 7R - specialist risk investigators (Workflow A). Deterministic agents (statistics, ML experts, rules); no LLM.

Each specialist investigates ONE category of risk for every supply node of the network, as of decision day t, and
returns a structured finding per node:
    score          probability from the specialist's own validated expert model (fusion experts, H = 30), or None
    flag           'elevated' | 'watch' | 'normal'
    evidence       [{id, kind: alert|signal, name, value, source, reliability, observation_time}]
    reliability    'high' (official source) | 'medium' (reputable / numeric signal) | 'low' (unverified only) | 'none'
    staleness_days age of the newest observation the specialist used (delayed evidence)
    missing        signals never observed in the last 90 days
    contradictions human-readable conflicts inside this specialist's evidence
    details        specialist-specific structured facts

Information access: only `SpecialistTools` (observable alert columns, observation_time <= t, the cycle's as-of
feature table). Hidden simulator columns are not reachable. A new specialist = one subclass + `register(...)`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..forecast.features import observable_tables, resolve

OFFICIAL = {"FDA enforcement report", "FDA recall notice", "FDA warning letter", "FDA Form 483", "FDA discontinuation notice",
            "credit agency", "weather service", "port authority", "supplier notification", "supplier allocation notice",
            "government emergency notice", "carrier notice", "CDC surveillance report", "national shortage list"}
REPUTABLE = {"news", "regulatory news", "trade press"}
ALERT_COLS = ["alert_id", "source", "family", "entity_type", "entity_text", "reported_category", "status", "text",
              "event_time", "publication_time", "observation_time", "forecast_prob", "duplicate_of"]


def source_reliability(src):
    return "high" if src in OFFICIAL else "medium" if src in REPUTABLE else "low"


class SpecialistTools:
    """Read-only, as-of access for specialists (bound to one cycle)."""

    def __init__(self, ctx, F, expert_probs):
        self.ctx, self.t = ctx, ctx.t
        self.F = F.set_index("node_id") if F is not None else None
        self.expert_probs = expert_probs or {}                            # group -> {node: p}
        a = observable_tables(ctx.tables)["alerts_v2"]
        a = a[(a.observation_time <= self.t) & a.duplicate_of.isna()]
        self._alerts = a[[c for c in ALERT_COLS if c in a.columns]].copy()
        self._alerts["node"] = [resolve(str(x))[0] if et == "supplier" else None for x, et in
                                zip(self._alerts.entity_text, self._alerts.entity_type)]
        tw = ctx.twin
        self.region = {m["node_id"]: m["region"] for m in tw["manufacturers"]} | {x["node_id"]: x["region"] for x in tw["api_suppliers"]}
        self.corridor = {}
        nv = observable_tables(ctx.tables).get("nodes_v2")
        if nv is not None and "corridor" in nv:
            self.corridor = dict(zip(nv.node_id, nv.corridor))

    def nodes(self):
        tw = self.ctx.twin
        return [m["node_id"] for m in tw["manufacturers"]] + [x["node_id"] for x in tw["api_suppliers"]]

    def alerts(self, lookback, categories=None, node=None, entity=None, sources=None):
        a = self._alerts
        a = a[a.observation_time > self.t - lookback]
        if categories is not None:
            a = a[a.reported_category.isin(categories)]
        if node is not None:
            a = a[a.node == node]
        if entity is not None:
            a = a[a.entity_text == entity]
        if sources is not None:
            a = a[a.source.isin(sources)]
        return a

    def feat(self, node, col):
        if self.F is None or node not in self.F.index or col not in self.F.columns:
            return np.nan
        v = self.F.at[node, col]
        return float(v) if v is not None and np.isfinite(v) else np.nan

    def score(self, group, node):
        return self.expert_probs.get(group, {}).get(node)


def _alert_ev(r):
    return dict(id=int(r.alert_id), kind="alert", name=str(r.reported_category), value=str(r.status), source=str(r.source),
                reliability=source_reliability(str(r.source)), observation_time=int(r.observation_time),
                text=str(r.text)[:140])


def _sig_ev(tools, node, sig, z_thr=2.0, sign=1):
    z, last, age = tools.feat(node, f"{sig}__z"), tools.feat(node, f"{sig}__last"), tools.feat(node, f"{sig}__age")
    if np.isfinite(z) and sign * z >= z_thr:
        return dict(id=f"sig:{sig}", kind="signal", name=sig, value=round(last, 4) if np.isfinite(last) else None,
                    z=round(z, 2), source="supplier signal feed", reliability="medium",
                    observation_time=int(tools.t - age) if np.isfinite(age) else None)
    return None


class Specialist:
    name = "base"
    groups = ()                        # fusion expert groups this specialist owns
    info_classes = ("reorganised",)
    signals = ()                       # (signal, sign) numeric signals; sign +1 = high is bad
    categories = ()                    # alert categories

    def investigate(self, tools, nodes, lookback=180, cfg=None):
        out = {}
        for n in nodes:
            out[n] = self.node_finding(tools, n, lookback, cfg)
        return out

    # generic numeric + alert finding; subclasses add contradictions / details
    def node_finding(self, tools, n, lookback, cfg):
        ev, missing, ages = [], [], []
        for sig, sign in self.signals:
            e = _sig_ev(tools, n, sig, sign=sign)
            if e:
                ev.append(e)
            nv, age = tools.feat(n, f"{sig}__n90"), tools.feat(n, f"{sig}__age")
            if not np.isfinite(nv) or nv == 0:
                missing.append(sig)
            elif np.isfinite(age):
                ages.append(age)
        al = tools.alerts(lookback, self.categories, node=n) if self.categories else tools.alerts(0)
        for r in al.itertuples():
            ev.append(_alert_ev(r)); ages.append(tools.t - r.observation_time)
        con = self.contradictions(tools, n, al, lookback)
        det = self.details(tools, n, lookback)
        return self._finish(tools, n, ev, missing, ages, con, det, cfg)

    def contradictions(self, tools, n, al, lookback):
        con = []
        rum = al[al.source == "unverified report"]
        for cat in sorted(set(rum.reported_category)):
            off = al[(al.reported_category == cat) & (al.source != "unverified report")]
            if len(off) == 0:
                con.append(f"unverified report of {cat} without official corroboration")
        return con

    def details(self, tools, n, lookback):
        return {}

    def _finish(self, tools, n, ev, missing, ages, con, det, cfg):
        stale_days = (cfg.stale_days if cfg is not None else 30)
        rel = "none"
        if ev:
            rels = {e["reliability"] for e in ev}
            rel = "high" if "high" in rels else "medium" if "medium" in rels else "low"
        score = None
        sc = [tools.score(g, n) for g in self.groups if tools.score(g, n) is not None]
        if sc:
            score = float(max(sc))
        recent_official = any(e["kind"] == "alert" and e["reliability"] == "high" and tools.t - e["observation_time"] <= 30 for e in ev)
        flag = "elevated" if (recent_official or any(e["kind"] == "signal" for e in ev) or (score is not None and score >= 0.066)) \
            else "watch" if ev else "normal"
        newest = min(ages) if ages else None
        return dict(score=score, flag=flag, evidence=ev, reliability=rel, staleness_days=None if newest is None else float(newest),
                    stale=bool(newest is not None and newest > stale_days), missing=missing, contradictions=con, details=det)


# ----------------------------------------------------------------------------------------------- specialists
class WeatherSpecialist(Specialist):
    name, groups = "weather", ("weather",)
    categories = ("storm_forecast", "natural_disaster")

    def node_finding(self, tools, n, lookback, cfg):
        reg = tools.region.get(n)
        a = tools.alerts(lookback)
        a = a[((a.entity_type == "region") & (a.entity_text == reg)) | (a.node == n)]
        a = a[a.reported_category.isin(self.categories)]
        ev = [_alert_ev(r) for r in a.itertuples()]
        ages = [tools.t - r.observation_time for r in a.itertuples()]
        con = []
        f = a[a.reported_category == "storm_forecast"]
        for evt, g in f.groupby("event_time"):
            g = g.sort_values("observation_time")
            if (g.status == "cancelled").any():
                con.append(f"storm forecast for day {int(evt)} was cancelled after being issued")
            p = g.forecast_prob.dropna().to_numpy()
            if len(p) >= 2 and p[-1] < p[0] - 0.1:
                con.append(f"storm forecast for day {int(evt)} revised down {p[0]:.2f} -> {p[-1]:.2f}")
        det = dict(region=reg, open_storm_prob=tools.feat(n, "ext_storm__prob"), open_forecasts=tools.feat(n, "ext_storm__n_open"))
        missing = [] if ev or np.isfinite(det["open_storm_prob"]) else ["no weather information for the region"]
        return self._finish(tools, n, ev, missing, ages, con, det, cfg)


class LogisticsSpecialist(Specialist):
    name, groups = "logistics", ("logistics",)
    signals = (("lead_time_dev_days", 1),)
    categories = ("logistics_disruption",)

    def node_finding(self, tools, n, lookback, cfg):
        r = super().node_finding(tools, n, lookback, cfg)
        cor = tools.corridor.get(n)
        a = tools.alerts(lookback, ("port_congestion_forecast",))
        a = a[a.entity_text == cor] if cor is not None else a.iloc[0:0]
        r["evidence"] += [_alert_ev(x) for x in a.itertuples()]
        if (a.status == "cancelled").any():
            r["contradictions"].append(f"port-congestion forecast for corridor {cor} cancelled")
        d30 = tools.feat(n, "lead_time_dev_days__d30")
        if len(a[a.status != "cancelled"]) and np.isfinite(d30) and d30 < 0:
            r["contradictions"].append("open port-congestion forecast while observed lead-time deviation is improving")
        r["details"].update(corridor=cor, open_port_prob=tools.feat(n, "ext_port__prob"), trade_risk=tools.feat(n, "ext_trade_risk__last"))
        if a.shape[0]:
            r["reliability"] = "high" if r["reliability"] != "high" else r["reliability"]
        return r


class OperationsSpecialist(Specialist):
    name, groups = "operations", ("operations", "buyer_books")
    info_classes = ("reorganised", "additional")
    signals = (("otif_rate", -1), ("fulfil_cv", 1), ("responsiveness_days", 1), ("utilisation", 1), ("batch_reject_rate", 1),
               ("deviations", 1), ("open_investigations", 1), ("release_delay_days", 1))
    categories = ("quality_deviation", "allocation", "planned_shutdown", "investigation_closed", "quality_failure")

    def contradictions(self, tools, n, al, lookback):
        con = super().contradictions(tools, n, al, lookback)
        dev = al[al.reported_category == "quality_deviation"]; clo = al[al.reported_category == "investigation_closed"]
        if len(dev) and len(clo) and clo.observation_time.max() > dev.observation_time.max():
            con.append("quality deviation reported, but the investigation was later closed")
        fill = tools.feat(n, "bb_fill28")
        bad = [s for s, _ in self.signals if np.isfinite(tools.feat(n, f"{s}__z")) and abs(tools.feat(n, f"{s}__z")) >= 2]
        if bad and np.isfinite(fill) and fill >= 0.95:
            con.append(f"supplier signals deteriorating ({', '.join(bad)}) but the buyer's own receipts are normal (fill {fill:.2f})")
        if len(al[al.reported_category == "allocation"]) and np.isfinite(tools.feat(n, "otif_rate__z")) and tools.feat(n, "otif_rate__z") > -0.5:
            con.append("allocation notice while reported on-time delivery is normal")
        return con

    def details(self, tools, n, lookback):
        return dict(buyer_fill28=tools.feat(n, "bb_fill28"), buyer_outstanding_cover_days=tools.feat(n, "bb_cover"),
                    buyer_cover_change_28d=tools.feat(n, "bb_cover_d28"), buyer_data_gap=tools.feat(n, "bb_gap28"))


class RegulatorySpecialist(Specialist):
    name, groups = "regulatory", ("regulatory",)
    categories = ("warning_letter", "inspection_findings", "corrective_action", "inspection_closed", "regulatory_action")

    def contradictions(self, tools, n, al, lookback):
        con = super().contradictions(tools, n, al, lookback)
        f = al[al.reported_category.isin(["inspection_findings", "warning_letter"]) & (al.source != "unverified report")]
        c = al[al.reported_category == "inspection_closed"]
        if len(f) and len(c) and c.observation_time.max() > f.observation_time.max():
            con.append("inspection findings later followed by a closed inspection")
        return con

    def details(self, tools, n, lookback):
        return dict(days_since_leading_alert=tools.feat(n, "al_days_since_leading"),
                    warning_letters_180d=tools.feat(n, "al_warning_letter__n180"), form483_180d=tools.feat(n, "al_form483__n180"))


class FinancialSpecialist(Specialist):
    name, groups = "financial", ("financial",)
    signals = (("credit_risk_score", 1), ("payment_terms_stress_days", 1))
    categories = ("financial_distress", "discontinuation_notice")

    def contradictions(self, tools, n, al, lookback):
        con = super().contradictions(tools, n, al, lookback)
        d = al[(al.reported_category == "financial_distress") & (al.source != "unverified report")]
        d30 = tools.feat(n, "credit_risk_score__d30")
        if len(d) and np.isfinite(d30) and d30 < 0:
            con.append("financial-distress report while the credit-risk score is improving")
        return con


class NetworkSpecialist(Specialist):
    name, groups = "network", ("network", "propagation")
    info_classes = ("reorganised", "additional")

    def node_finding(self, tools, n, lookback, cfg):
        tw = tools.ctx.twin
        P, LK, M, A = tw["products"], tw["links"], tw["manufacturers"], tw["api_suppliers"]
        mfr = {m["idx"]: m["node_id"] for m in M}
        mm = {(x["mfr"], x["molecule"]): A[x["api_node"]]["node_id"] for x in tw["mfr_molecule"]}
        mine = []
        for L in LK:
            site = mfr[L["mfr"]]; api = mm.get((L["mfr"], P[L["product"]]["molecule_id"]))
            if n in (site, api):
                mine.append((L["link_id"], L["product"], site, api, L["share0"]))
        nsrc = {}
        for L in LK:
            nsrc[L["product"]] = nsrc.get(L["product"], 0) + 1
        prods = sorted({p for _, p, _, _, _ in mine})
        det = dict(products=[dict(id=p, name=P[p].get("name", str(p)), critical=bool(P[p]["critical"]), single_source=nsrc[p] == 1,
                                  share=round(sum(s for _, q, _, _, s in mine if q == p), 3)) for p in prods],
                   links=[l for l, *_ in mine], apis=sorted({a for *_, a, _ in mine if a and a != n}),
                   downstream_sites=sorted({s for _, _, s, a, _ in mine if a == n}),
                   partner_risk=dict(distress=tools.feat(n, "pp_distress"), credit_z=tools.feat(n, "pp_credit_z"),
                                     event_reports=tools.feat(n, "pp_eventrep"), warning_letters=tools.feat(n, "pp_wl")),
                   sister_risk=dict(credit_z=tools.feat(n, "sis_credit_z"), distress=tools.feat(n, "sis_distress")),
                   region_peer_event_reports=tools.feat(n, "reg_peers_eventrep"))
        ev = []
        if (det["partner_risk"]["event_reports"] or 0) > 0:
            ev.append(dict(id="prop:partner_event", kind="signal", name="partner node has a recent event report", value=det["partner_risk"]["event_reports"],
                           source="network propagation", reliability="medium", observation_time=tools.t))
        if (det["partner_risk"]["distress"] or 0) > 0:
            ev.append(dict(id="prop:partner_distress", kind="signal", name="partner node financial distress", value=det["partner_risk"]["distress"],
                           source="network propagation", reliability="medium", observation_time=tools.t))
        crit_single = [d["id"] for d in det["products"] if d["critical"] and d["single_source"]]
        r = self._finish(tools, n, ev, [], [0] if ev else [], [], det, cfg)
        r["details"]["critical_single_source"] = crit_single
        if crit_single and r["flag"] == "normal":
            r["flag"] = "watch"
        return r


REGISTRY = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


for _c in (WeatherSpecialist, LogisticsSpecialist, OperationsSpecialist, RegulatorySpecialist, FinancialSpecialist, NetworkSpecialist):
    register(_c)


# ----------------------------------------------------------------------------------------------- aggregation
def aggregate(findings, nodes, round_, cfg, probs30=None):
    """Coordinator aggregation of the round's findings (list of SpecialistFinding)."""
    ok = [f for f in findings if f.status == "ok"]
    failed = [f.specialist for f in findings if f.status != "ok"]
    out, follow = {}, []
    for n in nodes:
        el = [f.specialist for f in ok if f.nodes.get(n, {}).get("flag") == "elevated"]
        con = [f"{f.specialist}: {c}" for f in ok for c in f.nodes.get(n, {}).get("contradictions", [])]
        miss = [f"{f.specialist}: {m}" for f in ok for m in f.nodes.get(n, {}).get("missing", [])]
        stale = [f.specialist for f in ok if f.nodes.get(n, {}).get("stale")]
        rels = [f.nodes.get(n, {}).get("reliability", "none") for f in ok if f.nodes.get(n, {}).get("flag") in ("elevated", "watch")]
        rel = "high" if "high" in rels else "medium" if "medium" in rels else "low" if "low" in rels else "none"
        p30 = (probs30 or {}).get(n)
        concern = len(el) >= 1 or (p30 is not None and p30 >= cfg.high_risk)
        fu = concern and (con or stale or failed) and round_ < cfg.max_rounds
        out[n] = dict(elevated_by=el, n_corroborating=len(el), contradictions=con, missing=miss, stale_specialists=stale,
                      reliability=rel, follow_up=bool(fu))
        if fu:
            for f in ok:
                if f.nodes.get(n, {}).get("contradictions") or f.nodes.get(n, {}).get("stale"):
                    follow.append((f.specialist, n))
            for s in failed:
                follow.append((s, n))
    fl = {}
    for s, n in follow:
        fl.setdefault(s, set()).add(n)
    return out, failed, [dict(specialist=s, nodes=sorted(v), reason="contradictory, stale or missing evidence on a node of concern")
                         for s, v in sorted(fl.items())]
