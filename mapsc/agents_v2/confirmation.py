"""
Phase 7R - disruption confirmation (deterministic; the ONLY entry to Workflow B).

A disruption at a network node is CONFIRMED at day t only from evidence observable at t:
  authoritative_report   a non-duplicate `event_report` from an authoritative source, resolved from its TEXT to a
                         network node with confidence >= 0.9 (regional reports: every network node of the region)
  corroborated_reports   >= 2 event reports from different non-authoritative sources (news, trade press) on the same
                         node within 30 days
  observed_line_stop     a supplier line that is inactive in the buyer's own weekly snapshot
Never a confirmation: rumours ('unverified report'), forecasts, early-warning categories, model probabilities, risk
reports, or any hidden simulator field. A reported closure after the confirmation ends it.
Reads only `tools.alerts_asof`-style observable columns (no `entity`, `true_*`, label or event tables).
"""
from __future__ import annotations

import numpy as np

from ..forecast.features import observable_tables, resolve
from .messages import ConfirmedDisruption

AUTHORITATIVE = {"FDA enforcement report", "FDA recall notice", "supplier notification", "government emergency notice",
                 "carrier notice", "regulatory news"}
CORROBORATING = {"news", "trade press"}
OBS_COLS = ["alert_id", "source", "family", "entity_type", "entity_text", "reported_category", "status", "event_time",
            "observation_time", "duplicate_of"]
CLOSED = {"investigation_closed", "inspection_closed"}


def observable_alerts(tables, t, lookback=365):
    a = observable_tables(tables)["alerts_v2"]
    a = a[(a.observation_time <= t) & (a.observation_time > t - lookback)]
    return a[[c for c in OBS_COLS if c in a.columns]]


class ConfirmationAgent:
    name = "confirmation"

    def __init__(self, ctx):
        self.ctx = ctx
        self.confirmed = {}                                  # node -> ConfirmedDisruption msg id (active)
        self.first = {}                                      # node -> first observation day of the confirming evidence

    def _links(self, node):
        tw = self.ctx.twin
        P = tw["products"]; mm = {(x["mfr"], x["molecule"]): tw["api_suppliers"][x["api_node"]]["node_id"] for x in tw["mfr_molecule"]}
        out = []
        for L in tw["links"]:
            site = tw["manufacturers"][L["mfr"]]["node_id"]
            if node in (site, mm.get((L["mfr"], P[L["product"]]["molecule_id"]))):
                out.append(int(L["link_id"]))
        return out

    def run(self):
        ctx = self.ctx; t = ctx.t; tw = ctx.twin
        nodes = {m["node_id"]: m["region"] for m in tw["manufacturers"]} | {x["node_id"]: x["region"] for x in tw["api_suppliers"]}
        a = observable_alerts(ctx.tables, t)
        rep = a[(a.family == "event_report") & a.duplicate_of.isna()].sort_values(["observation_time", "alert_id"])
        cand = {}
        for r in rep.itertuples():
            if r.entity_type == "region":
                hit = [(n, 1.0) for n, reg in nodes.items() if reg == r.entity_text]
            else:
                nid, conf, _ = resolve(str(r.entity_text))
                hit = [(nid, conf)] if nid in nodes else []
            for n, conf in hit:
                cand.setdefault(n, []).append((r, conf))
        new = []
        for n, rs in cand.items():
            if n in self.confirmed:
                continue
            auth = [(r, c) for r, c in rs if r.source in AUTHORITATIVE and c >= 0.9]
            cor = [(r, c) for r, c in rs if r.source in CORROBORATING and c >= 0.9 and r.observation_time > t - 30]
            basis = None
            if auth:
                basis, use = "authoritative_report", auth
            elif len({r.source for r, _ in cor}) >= 2:
                basis, use = "corroborated_reports", cor
            if basis:
                new.append((n, basis, use))
        act = np.asarray(ctx.obs["snapshot"]["active"], bool)
        for l in np.where(~act)[0]:
            L = tw["links"][int(l)]; n = tw["manufacturers"][L["mfr"]]["node_id"]
            if n not in self.confirmed and all(x[0] != n for x in new):
                new.append((n, "observed_line_stop", []))
        msgs = []
        for n, basis, use in new:
            m = ConfirmedDisruption(meta=ctx.meta(self.name, evidence=[f"alert:{int(r.alert_id)}" for r, _ in use] or [f"obs:{t}"],
                                                  tool="confirmation_rules_v1", available_at=max([int(r.observation_time) for r, _ in use], default=t),
                                                  status="confirmed"),
                                    node=n, reported_type=(use[0][0].reported_category if use else "discontinuation"), basis=basis,
                                    alert_ids=[int(r.alert_id) for r, _ in use], sources=sorted({r.source for r, _ in use}),
                                    links=self._links(n), first_observed=min([int(r.observation_time) for r, _ in use], default=t))
            ctx.put(m); self.confirmed[n] = m.meta.msg_id; self.first[n] = m.first_observed; msgs.append(m)
        clo = a[a.reported_category.isin(CLOSED)]
        for n in list(self.confirmed):
            for r in clo.itertuples():
                if resolve(str(r.entity_text))[0] == n and r.observation_time > self.first[n]:
                    del self.confirmed[n]
                    break
        return msgs

    def active(self):
        return [self.ctx.get(i) for i in self.confirmed.values()]
