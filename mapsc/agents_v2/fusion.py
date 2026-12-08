"""
Phase 7R - specialist evidence fusion on top of the Phase 3 forecaster (deterministic, validated, calibrated).

The Phase 3 RiskForecaster stays the baseline and the default source of every disruption probability. This module
answers one question with held-out data: does organising the evidence by specialist, or giving the specialists
information Phase 3 does not use, improve the probabilities?

Feature ownership (every Phase 3 column belongs to exactly one group):
  REORGANISED (same information as Phase 3, regrouped by specialist)
    weather       ext_storm__*, al_region_eventrep__n30
    logistics     ext_port__*, ext_trade_risk__*, lead_time_dev_days__*
    operations    otif / fulfil_cv / responsiveness / utilisation / batch_reject / deviations / open_investigations /
                  release_delay signals, al_qdev, al_allocation, al_planned
    regulatory    al_warning_letter, al_form483, al_capa, al_resolved, al_days_since_leading
    financial     credit_risk_score, payment_terms_stress_days, al_distress, al_disc_notice
    network       net_*, tier
    corroboration al_rumour, al_eventrep, al_sources, al_dups, al_res_conf, al_region_vague (coordinator-level)
  ADDITIONAL (information the Phase 3 model never sees)
    buyer_books   the buyer's OWN order / receipt / outstanding ledger per supplier node (link_daily *_obs):
                  28-day fill ratio, outstanding cover, cover change, data-gap share          (operations specialist)
    propagation   partner nodes' evidence (API maker <-> manufacturer), sister sites (same parent) and region peers:
                  max distress / credit z / event reports / quality deviations / warning letters    (network specialist)

Protocol (docs/v2/PHASE7R_DESIGN.md §4): experts = one regularised logistic regression per group and horizon, fitted
on TRAIN only. Their predictions on VALIDATION are out-of-sample (disjoint networks). Meta-models are fitted on
validation with 2-fold network cross-fitting; the variant is SELECTED on cross-fitted validation log loss before the
test set is touched; the test set is used once for the final comparison against Phase 3.
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZONS = (7, 14, 30, 60)
OPS_SIG = ("otif_rate", "fulfil_cv", "responsiveness_days", "utilisation", "batch_reject_rate", "deviations",
           "open_investigations", "release_delay_days")
GROUPS_REORG = ("weather", "logistics", "operations", "regulatory", "financial", "network", "corroboration")
GROUPS_ADD = ("buyer_books", "propagation")
SPECIALIST_OF = dict(weather="weather", logistics="logistics", operations="operations", regulatory="regulatory",
                     financial="financial", network="network", corroboration="coordinator",
                     buyer_books="operations", propagation="network")
BB_COLS = ["bb_fill28", "bb_cover", "bb_cover_d28", "bb_gap28", "bb_orders_d28"]
PROP_COLS = ["pp_distress", "pp_credit_z", "pp_eventrep", "pp_qdev", "pp_wl", "sis_credit_z", "sis_distress", "reg_peers_eventrep"]
VARIANTS = {
    "phase3": [],                                                    # baseline: Phase 3 probability unchanged
    "experts_reorg": list(GROUPS_REORG),                             # specialists alone (reorganised information)
    "phase3+reorg": ["p3"] + list(GROUPS_REORG),                     # value of reorganisation on top of Phase 3
    "phase3+additional": ["p3"] + list(GROUPS_ADD),                  # value of genuinely additional information
    "phase3+reorg+additional": ["p3"] + list(GROUPS_REORG) + list(GROUPS_ADD),
}


def group_of(col):
    b = col.split("__")[0]
    if col.startswith("ext_storm") or col == "al_region_eventrep__n30":
        return "weather"
    if col.startswith(("ext_port", "ext_trade")) or b == "lead_time_dev_days":
        return "logistics"
    if b in OPS_SIG or b in ("al_qdev", "al_allocation", "al_planned"):
        return "operations"
    if b in ("al_warning_letter", "al_form483", "al_capa", "al_resolved") or col == "al_days_since_leading":
        return "regulatory"
    if b in ("credit_risk_score", "payment_terms_stress_days", "al_distress", "al_disc_notice"):
        return "financial"
    if col.startswith("net_") or col in ("tier", "region"):
        return "network"
    if b in ("al_rumour", "al_eventrep", "al_sources", "al_dups", "al_res_conf", "al_region_vague"):
        return "corroboration"
    if col in BB_COLS:
        return "buyer_books"
    if col in PROP_COLS:
        return "propagation"
    return None


def group_columns(cols):
    g = {}
    for c in cols:
        k = group_of(c)
        if k is not None:
            g.setdefault(k, []).append(c)
    return g


REGIONS = ("CN", "EU", "IN", "PR", "US")


def _X(F, cols):
    X = F[[c for c in cols if c not in ("tier", "region")]].astype(np.float32).to_numpy()
    if "tier" in cols:
        X = np.c_[X, (F["tier"] == "api_supplier").to_numpy(np.float32)]
    if "region" in cols:
        X = np.c_[X, np.stack([(F["region"] == r).to_numpy(np.float32) for r in REGIONS], 1)]
    return X


# ------------------------------------------------------------------------------------------------ additional info
def buyer_books(link_daily, links, rows, window=28):
    """rows: DataFrame [scenario_id, node_id, t]. link_daily: [scenario_id, link_id, day, orders_obs, receipts_obs,
    outstanding_obs] (observable). Uses days <= t - 1 only."""
    out = np.full((len(rows), len(BB_COLS)), np.nan, np.float32)
    LD = dict(tuple(link_daily.groupby("scenario_id", sort=False)))
    LKS = dict(tuple(links.groupby("scenario_id", sort=False)))
    rows = rows.reset_index(drop=True)
    for sid, R in rows.groupby("scenario_id", sort=False):
        L = LD.get(sid)
        if L is None or not len(L):
            continue
        lk = LKS[sid]
        T = int(L.day.max()) + 1
        arr = {k: np.full((lk.link_id.max() + 1, T), np.nan) for k in ("orders_obs", "receipts_obs", "outstanding_obs")}
        li, di = L.link_id.to_numpy(), L.day.to_numpy()
        for k in arr:
            arr[k][li, di] = L[k].to_numpy()
        node_links = {}
        for r in lk.itertuples():
            node_links.setdefault(r.manufacturer, []).append(r.link_id); node_links.setdefault(r.api_supplier, []).append(r.link_id)
        cache = {}
        for idx, node, t in zip(R.index, R.node_id, R.t):
            ls = node_links.get(node)
            if not ls:
                continue
            if node not in cache:
                o = arr["orders_obs"][ls]; rc = arr["receipts_obs"][ls]; st = arr["outstanding_obs"][ls]
                ok = np.isfinite(rc) & np.isfinite(o)
                cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
                cache[node] = dict(o=cs(np.where(ok, o, 0).sum(0)), r=cs(np.where(ok, rc, 0).sum(0)), n=cs(ok.mean(0)),
                                   st=np.nansum(st, 0) if np.isfinite(st).any() else np.full(T, np.nan),
                                   stok=np.isfinite(st).all(0))
            c = cache[node]; t = int(t)
            if t < window + 30:
                continue
            a, b = t - window, t                                       # days a .. t-1
            so, sr = c["o"][b] - c["o"][a], c["r"][b] - c["r"][a]
            nobs = c["n"][b] - c["n"][a]
            od = so / max(nobs, 1e-9)
            fill = sr / so if so > 1e-9 else np.nan
            def last_st(d):
                j = np.where(c["stok"][max(0, d - 7):d])[0]
                return c["st"][max(0, d - 7) + j[-1]] if len(j) else np.nan
            cov = last_st(t) / od if od > 1e-9 else np.nan
            o2 = (c["o"][a] - c["o"][a - window]) / max(c["n"][a] - c["n"][a - window], 1e-9)
            cov2 = last_st(a) / o2 if o2 > 1e-9 else np.nan
            out[idx] = [fill, cov, cov - cov2 if np.isfinite(cov) and np.isfinite(cov2) else np.nan, 1 - nobs / window,
                        (od - o2) / o2 if o2 > 1e-9 else np.nan]
    return pd.DataFrame(out, columns=BB_COLS)


def propagation(F, links, nodes_v2):
    """Partner / sister / region-peer evidence from the SAME as-of feature table (rows of other nodes, same day t)."""
    key = ["scenario_id", "t"]
    base = F[["scenario_id", "node_id", "t", "al_distress__n30", "credit_risk_score__z", "al_eventrep__n30", "al_qdev__n30",
              "al_warning_letter__n180"]].copy()
    pairs = links[["scenario_id", "manufacturer", "api_supplier"]].drop_duplicates()
    pp = pd.concat([pairs.rename(columns=dict(manufacturer="node_id", api_supplier="partner")),
                    pairs.rename(columns=dict(api_supplier="node_id", manufacturer="partner"))])
    nb = base.rename(columns={"node_id": "partner"})
    m = F[["scenario_id", "node_id", "t"]].merge(pp, on=["scenario_id", "node_id"], how="left").merge(nb, on=key + ["partner"], how="left")
    agg = m.groupby(["scenario_id", "node_id", "t"], sort=False).agg(
        pp_distress=("al_distress__n30", "max"), pp_credit_z=("credit_risk_score__z", "max"), pp_eventrep=("al_eventrep__n30", "max"),
        pp_qdev=("al_qdev__n30", "max"), pp_wl=("al_warning_letter__n180", "max")).reset_index()
    nv = nodes_v2[["scenario_id", "node_id", "parent_id", "region"]]
    b2 = base.merge(nv, on=["scenario_id", "node_id"], how="left")
    sis = F[["scenario_id", "node_id", "t"]].merge(nv, on=["scenario_id", "node_id"], how="left")
    sis = sis.merge(b2[key + ["node_id", "parent_id", "credit_risk_score__z", "al_distress__n30"]].rename(columns={"node_id": "sib"}),
                    on=key + ["parent_id"], how="left")
    sis = sis[sis.sib != sis.node_id]
    sa = sis.groupby(["scenario_id", "node_id", "t"], sort=False).agg(sis_credit_z=("credit_risk_score__z", "max"),
                                                                       sis_distress=("al_distress__n30", "max")).reset_index()
    reg = F[["scenario_id", "node_id", "t"]].merge(nv[["scenario_id", "node_id", "region"]], on=["scenario_id", "node_id"], how="left")
    rr = b2.assign(ev=(b2.al_eventrep__n30 > 0).astype(float)).groupby(key + ["region"]).ev.sum().rename("reg_ev").reset_index()
    reg = reg.merge(rr, on=key + ["region"], how="left")
    own = (F.al_eventrep__n30.to_numpy() > 0).astype(float)
    reg_peers = reg.reg_ev.fillna(0).to_numpy() - own
    out = F[["scenario_id", "node_id", "t"]].merge(agg, on=["scenario_id", "node_id", "t"], how="left") \
                                            .merge(sa, on=["scenario_id", "node_id", "t"], how="left")
    out["reg_peers_eventrep"] = reg_peers
    return out[PROP_COLS].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ models
def _lr(C=0.1):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=400))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class SpecialistExperts:
    """One logistic expert per (group, horizon), fitted on TRAIN."""

    def __init__(self, groups, models=None):
        self.groups, self.models = groups, models or {}

    def fit(self, F, H, y):
        for g, cols in self.groups.items():
            self.models[(g, H)] = _lr().fit(_X(F, cols), y)
        return self

    def predict_logits(self, F, H):
        return {g: logit(self.models[(g, H)].predict_proba(_X(F, cols))[:, 1]) for g, cols in self.groups.items()
                if (g, H) in self.models}

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        joblib.dump(dict(groups=self.groups, models=self.models), os.path.join(d, "experts.joblib"), compress=3)

    @classmethod
    def load(cls, d):
        a = joblib.load(os.path.join(d, "experts.joblib"))
        return cls(a["groups"], a["models"])


def meta_matrix(logits, p3, variant):
    cols = VARIANTS[variant]
    Z = [logit(p3) if c == "p3" else logits[c] for c in cols]
    return np.c_[tuple(Z)] if Z else None


class FusionModel:
    """Selected meta-model per horizon (or None = Phase 3 unchanged)."""

    def __init__(self, experts, chosen, metas):
        self.experts, self.chosen, self.metas = experts, chosen, metas      # chosen[H] = variant name

    def predict(self, F, p3_by_h):
        out = {}
        for H in HORIZONS:
            v = self.chosen.get(H, "phase3")
            if v == "phase3":
                out[H] = np.asarray(p3_by_h[H], float)
            else:
                lg = self.experts.predict_logits(F, H)
                out[H] = self.metas[H].predict_proba(meta_matrix(lg, p3_by_h[H], v))[:, 1]
        return out
