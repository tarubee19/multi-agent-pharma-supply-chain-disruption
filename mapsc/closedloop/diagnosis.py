"""
Phase 6 - event observation and diagnosis (design §5). Planning side: observable information only.

observed_events(tables, t, twin)  -> event reports seen by t (entity resolved from TEXT, reported type, reported onset,
                                     observation time, reported closure), merged per node.
DurationModel                     -> type-conditioned duration survival from the TRAINING split (Kaplan-Meier, censored
                                     at the data horizon) and severity / ramp priors. Residual duration is conditioned
                                     on survival to the elapsed time; no restart date is ever read.
diagnose(state, ...)              -> per active event: affected links, observed capacity loss (receipts shortfall),
                                     estimated current loss (online PIML, v1, fitted on days < t; else type prior),
                                     uncertain future (3 residual-duration branches), simulator-format events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..agents.diagnosis import online_piml
from ..forecast.features import observable_tables, resolve

SUPPLY_TYPES = ["quality_failure", "regulatory_action", "api_shortage", "natural_disaster", "logistics_disruption",
                "discontinuation"]
CAP_TYPES = ["quality_failure", "regulatory_action", "api_shortage", "natural_disaster"]
RESOLVED_CATS = {"investigation_closed", "inspection_closed"}
MERGE_DAYS = 60
LOOKBACK = 365
BRANCH_Q = (0.25, 0.5, 0.75)
BRANCH_W = (0.25, 0.5, 0.25)


# ----------------------------------------------------------------------------------------------- duration model
class DurationModel:
    def __init__(self, train_events: pd.DataFrame, horizon=730):
        ev = train_events[train_events.category == "supply"].copy()
        end = ev.end_day.to_numpy(float)
        obs_end = np.where(np.isfinite(end), np.minimum(end, horizon), horizon)
        ev["d"] = np.maximum(obs_end - ev.start_day.to_numpy(float), 1.0)
        ev["c"] = ~(np.isfinite(end) & (end <= horizon))                # censored at the data horizon
        self.km = {}
        for k in SUPPLY_TYPES + ["unknown"]:
            g = ev if k == "unknown" else ev[ev.event_type == k]
            self.km[k] = self._km(g.d.to_numpy(), g.c.to_numpy())
        med = ev.groupby("event_type")[["severity", "theta_down", "theta_up", "leadtime_mult", "transit_loss"]].median()
        self.sev = {k: float(med.severity.get(k, np.nan)) for k in SUPPLY_TYPES}
        self.sev["unknown"] = float(ev[ev.event_type.isin(CAP_TYPES)].severity.median())
        self.theta = {k: (float(med.theta_down.get(k, np.nan)), float(med.theta_up.get(k, np.nan))) for k in CAP_TYPES}
        self.theta["unknown"] = (float(ev[ev.event_type.isin(CAP_TYPES)].theta_down.median()),
                                 float(ev[ev.event_type.isin(CAP_TYPES)].theta_up.median()))
        self.lt_mult = float(med.leadtime_mult.get("logistics_disruption", 2.0))
        self.reject = float(ev[ev.event_type == "quality_failure"].reject_rate.median())

    @staticmethod
    def _km(d, c):
        o = np.argsort(d); d, c = d[o], c[o]
        times = np.unique(d[~c])
        S, surv = 1.0, []
        for x in times:
            at_risk = (d >= x).sum(); ev_ = ((d == x) & ~c).sum()
            S *= 1 - ev_ / max(at_risk, 1)
            surv.append(S)
        return times, np.array(surv)

    def survival(self, k, x):
        times, surv = self.km.get(k, self.km["unknown"])
        j = np.searchsorted(times, x, side="right") - 1
        return 1.0 if j < 0 else float(surv[j])

    def residual(self, k, elapsed, qs=BRANCH_Q, cap=365):
        """Quantiles of D - e given D > e (e = elapsed days). Residual capped at `cap` when the KM curve stays flat."""
        times, surv = self.km.get(k, self.km["unknown"])
        s0 = self.survival(k, elapsed)
        out = []
        for q in qs:
            target = s0 * (1 - q)
            idx = np.where((times > elapsed) & (surv <= target + 1e-12))[0]
            out.append(float(min(cap, times[idx[0]] - elapsed)) if len(idx) else float(cap))
        return [max(7.0, x) for x in out]


# ----------------------------------------------------------------------------------------------- observed events
def observed_events(tables, t, twin, lookback=LOOKBACK):
    """Event reports observable at t, merged per resolved node. Returns list of dicts (known facts + uncertainty)."""
    a = observable_tables(tables)["alerts_v2"]
    a = a[(a.observation_time <= t) & (a.observation_time > t - lookback)]
    rep = a[(a.family == "event_report") & a.duplicate_of.isna()].sort_values(["observation_time", "alert_id"])
    mfr_region = {m["node_id"]: m["region"] for m in twin["manufacturers"]}
    nodes = {m["node_id"] for m in twin["manufacturers"]} | {x["node_id"] for x in twin["api_suppliers"]}
    regions = {m["region"] for m in twin["manufacturers"]} | {x["region"] for x in twin["api_suppliers"]}
    recs = []
    for r in rep.itertuples():
        txt = str(r.entity_text)
        conf = 1.0
        if r.entity_type == "region":
            node = f"REGION-{txt}" if txt in regions else None
        else:
            node, conf, reg = resolve(txt)
            if node is None and reg is not None:                       # vague text: resolve by elimination in-network
                cand = [n for n, rg in mfr_region.items() if rg == reg]
                node, conf = (cand[0], 0.5) if len(cand) == 1 else (None, 0.0)
            if node is not None and node not in nodes:
                node = None
        rtype = r.reported_category if r.reported_category in SUPPLY_TYPES else "unknown"
        recs.append(dict(node=node, type=rtype, onset_reported=int(r.event_time), observed_at=int(r.observation_time),
                         alert_id=int(r.alert_id), confidence=float(conf), source=str(r.source)))
    events = []
    for x in recs:
        if x["node"] is None:
            continue
        hit = [e for e in events if e["node"] == x["node"] and abs(e["onset_reported"] - x["onset_reported"]) <= MERGE_DAYS]
        if hit:
            e = hit[0]
            e["alert_ids"].append(x["alert_id"])
            e["onset_reported"] = min(e["onset_reported"], x["onset_reported"])
            if e["type"] == "unknown" and x["type"] != "unknown":
                e["type"] = x["type"]
            e["confidence"] = max(e["confidence"], x["confidence"])
        else:
            events.append(dict(node=x["node"], type=x["type"], onset_reported=x["onset_reported"], observed_at=x["observed_at"],
                               alert_ids=[x["alert_id"]], confidence=x["confidence"], closed_reported=None))
    clo = a[a.reported_category.isin(RESOLVED_CATS)]
    for e in events:                                                   # reported closure AFTER the event report
        for r in clo.itertuples():
            nid = resolve(str(r.entity_text))[0]
            if nid == e["node"] and r.observation_time > e["observed_at"]:
                e["closed_reported"] = int(r.observation_time)
    unresolved = [x for x in recs if x["node"] is None]
    return events, unresolved


# ----------------------------------------------------------------------------------------------- diagnosis
def affected_links(node, links, twin):
    if node.startswith("REGION-"):
        reg = node.split("-", 1)[1]
        rn = {m["node_id"] for m in twin["manufacturers"] if m["region"] == reg} | \
             {x["node_id"] for x in twin["api_suppliers"] if x["region"] == reg}
        return [int(j) for j in range(len(links)) if links.mfr.iat[j] in rn or links.api.iat[j] in rn]
    return [int(j) for j in range(len(links)) if links.mfr.iat[j] == node or links.api.iat[j] == node]


def _ffill_pad(x, T=730):
    y = pd.DataFrame(x.T).ffill().bfill().fillna(0.0).to_numpy().T
    if y.shape[1] < T:
        y = np.concatenate([y, np.repeat(y[:, -1:], T - y.shape[1], 1)], 1)
    return y[:, :T]


def observed_loss(state, ls, lead_days, window=14):
    """Fact: 1 - receipts over the last `window` days / orders placed one lead time earlier (missing days skipped)."""
    t = state.t
    if t <= window + 1 or not ls:
        return 0.0
    num = den = 0.0
    for l, L in zip(ls, lead_days):
        r = state.hist["receipts"][l, t - window:t]
        lo, hi = max(0, t - window - L), max(1, t - L)
        o = state.hist["orders"][l, lo:hi]
        num += np.nansum(r); den += np.nanmean(o) * window if np.isfinite(o).any() else 0.0
    return float(np.clip(1 - num / den, 0.0, 1.0)) if den > 1e-9 else 0.0


def diagnose(state, links, twin, dur: DurationModel, mode="piml"):
    """mode: 'piml' (PIML current loss, prior if not visible), 'prior' (type prior only). Returns dict with
    events (diagnosed), branches (list of lists of simulator-format events, weights) and inactive-line facts."""
    t = state.t
    LK = twin["links"]; P = twin["products"]
    nominal = np.array([P[L["product"]]["base_demand"] * L["share0"] for L in LK])
    lead_days = np.array([L["transit_days"] + 3 for L in LK])
    fg = {m["node_id"]: m["fg_days"] for m in twin["manufacturers"]}
    diag = []
    for e in state.events:
        if e.get("closed_reported") is not None:
            continue
        ls = affected_links(e["node"], links, twin)
        if not ls:
            continue
        k = e["type"]
        obs_loss = observed_loss(state, ls, lead_days[ls])
        onset = e["onset_reported"]
        sev_p, on_p = np.nan, np.nan
        if mode == "piml" and k not in ("discontinuation", "logistics_disruption") and t > 160:
            G = {n: _ffill_pad(state.hist[n][ls]) for n in ("orders", "receipts", "outstanding")}
            on, sv = online_piml(G, np.full(len(ls), t - 1), nominal[ls], lead_days[ls])
            if np.isfinite(sv).any():
                sev_p = float(np.nanmean(sv)); on_p = float(np.nanmin(on))
        prior = dur.sev.get(k, dur.sev["unknown"]) if k != "unknown" else dur.sev["unknown"]
        est = sev_p if np.isfinite(sev_p) else prior
        elapsed = max(0, t - onset)
        buffer = max([fg.get(links.mfr.iat[l], 0) for l in ls] + [0])
        # physically recovered: impact window long passed, no shortfall visible and PIML sees none -> not active now
        recovered = (elapsed > buffer + 42) and obs_loss < 0.05 and not (np.isfinite(sev_p) and sev_p > 0.2)
        res_q = dur.residual(k if k in SUPPLY_TYPES else "unknown", elapsed)
        diag.append(dict(node=e["node"], type=k, type_known=k != "unknown", onset_reported=onset, observed_at=e["observed_at"],
                         onset_piml=on_p, links=ls, observed_loss=obs_loss, est_loss_piml=sev_p, est_loss_prior=prior,
                         est_loss=float(est), loss_uncertainty=float(abs(est - prior)) if np.isfinite(sev_p) else None,
                         elapsed=elapsed, residual_q=res_q, active=not recovered, confidence=e["confidence"]))
    act = [d for d in diag if d["active"]]
    branches = []
    for b in range(len(BRANCH_Q)):                                     # comonotone joint branches (all short / median / long)
        evs = []
        for d in act:
            end = t + int(round(d["residual_q"][b]))
            if d["type"] == "discontinuation":
                for l in d["links"]:
                    evs.append(dict(type="discontinuation", category="supply", tier="product_line", node=f"LINK-{int(l)}", start=d["onset_reported"], end=None))
            elif d["type"] == "logistics_disruption":
                evs.append(dict(type="logistics_disruption", category="supply", tier="lane", node=d["node"], start=d["onset_reported"],
                                end=end, loss=float(np.clip(d["est_loss"], 0, 1)), lt_mult=dur.lt_mult))
            else:
                td, tu = dur.theta.get(d["type"], dur.theta["unknown"])
                evs.append(dict(type=d["type"] if d["type"] in CAP_TYPES else "quality_failure", category="supply", tier="node",
                                node=d["node"], start=d["onset_reported"], end=end, floor=float(np.clip(1 - d["est_loss"], 0, 1)),
                                theta_down=td, theta_up=tu, **({"reject": dur.reject} if d["type"] == "quality_failure" else {})))
        branches.append(evs)
    inactive = [int(l) for l in np.where(~np.asarray(state.known["active"], bool))[0]]
    return dict(events=diag, active_nodes=sorted({d["node"] for d in act}), branches=branches if act else [[]],
                branch_w=list(BRANCH_W) if act else [1.0], res_min=min((min(d["residual_q"]) for d in act), default=None),
                inactive_links=inactive)
