"""
Phase 4 -> Phase 5 interface: weighted probabilistic disruption scenarios for one network and prediction day.

    gen = ScenarioGenerator.load("results/v2/phase4/generator")
    res = gen.generate(tables, prediction_day=t, risk_forecaster=fc, twin=network_twin("test", 7),
                       n_scenarios=1000, seed=0, probability_mode="nominal", api_mode="learned")
    res.scenarios / res.events / res.node_risk / res.meta

Uses ONLY observable tables (Phase 3 feature builder filters hidden columns) and a digital twin stripped to planned
maintenance. It never reads event truth: the perfect-information reference lives in impact_evaluate and is not
imported here.

Method (docs/v2/PHASE4_DESIGN.md §4):
  F_i(H)  = Phase 3 p_cal_monotone (after the probability-mode transform; clipped to [0, .999], running max over H)
  interval probabilities (0,7],(7,14],(14,30],(30,60] = successive differences; 1 - F(60) = no onset within 60 days
  type    q_i(k) from the type model;  p_ik = F_i(60) q_i(k)
  shared  types (disaster: region, logistics: corridor, discontinuation: parent): s_ik = rho_k p_ik ; one ROOT per group
          with prob max_i s_ik ; node i hit given root with prob s_ik / max ; root onset from the max node's timing
  idiosyncratic Bernoulli a_i = F_i(60) - sum_k s_ik, type from the non-shared mass
  at most one onset per node in the window (Phase 1 episode rule: earliest kept)
  impact  joint draws from the impact model (disaster roots share one draw across hit nodes)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from .features import build_features, observable_tables
from .impact_dataset import APPLICABLE, TYPES
from .scenario_adapter import exposure, impact_metrics, run, strip_twin, to_sim_events

HS = (7, 14, 30, 60)
SHARED = {"natural_disaster": "region", "logistics_disruption": "corridor", "discontinuation": "parent_id"}
MODES = ("nominal", "scale_0.7", "scale_1.5", "severe", "noisy", "historical")
API_MODES = ("learned", "historical", "shrink")
VERSION = "pharmanet-v2-phase4-1.0"
EVENT_COLS = ["scenario_id", "root_id", "shared_root", "node_id", "tier", "region", "event_type", "onset_day", "onset_offset", "severity",
              "duration", "permanent", "theta_down", "theta_up", "reject_rate", "leadtime_mult", "link_id", "exposed_sites", "exposed_apis",
              "exposed_products"]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sig(x):
    return 1 / (1 + np.exp(-x))


def transform(F, base, mode, tier, api_mode):
    """F: (n,4) cumulative probabilities; base: (n,4) tier base rates. Returns transformed F and a change report."""
    G = F.copy()
    if mode == "scale_0.7":
        G = 0.7 * F
    elif mode == "scale_1.5":
        G = 1.5 * F
    elif mode == "severe":
        G = _sig(_logit(F) + 0.5)
    elif mode == "noisy":
        G = _sig(0.8 * _logit(F) + 0.2 * _logit(base))
    elif mode == "historical":
        G = base.copy()
    api = np.asarray(tier) == "api_supplier"
    if api_mode == "historical":
        G[api] = base[api]
    elif api_mode == "shrink":
        G[api] = 0.5 * G[api] + 0.5 * base[api]
    clipped = int((G > 0.999).sum() + (G < 0).sum())
    G = np.clip(G, 0.0, 0.999)
    mono = np.maximum.accumulate(G, axis=1)
    return mono, dict(clipped=clipped, monotone_fixed=int((mono > G + 1e-12).sum()))


@dataclass
class ScenarioResult:
    scenarios: pd.DataFrame
    events: pd.DataFrame
    node_risk: pd.DataFrame
    meta: dict = field(default_factory=dict)


class ScenarioGenerator:
    def __init__(self, type_model, impact_model, rho, base_rates, cols, versions):
        self.type_model, self.impact_model, self.rho, self.base_rates, self.cols = type_model, impact_model, rho, base_rates, cols
        self.versions = versions

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        joblib.dump(self, os.path.join(d, "generator.joblib"), compress=3)

    @staticmethod
    def load(d):
        return joblib.load(os.path.join(d, "generator.joblib"))

    # ------------------------------------------------------------------ risk
    def node_risk(self, tables, t, fc, probability_mode="nominal", api_mode="learned", active_nodes=(), use_type_model=True):
        assert probability_mode in MODES and api_mode in API_MODES
        ob = observable_tables(tables)
        nv = ob["nodes_v2"].sort_values(["scenario_id", "node_id"]).reset_index(drop=True)
        F = build_features(tables, nv[["scenario_id", "node_id"]], [t])
        pr = fc.predict_features(F)
        wide = pr.pivot_table(index=["scenario_id", "node_id"], columns="horizon", values=["p_raw", "p_cal", "p_cal_monotone"])
        R = nv[["scenario_id", "node_id", "tier", "region", "corridor", "parent_id"]].copy()
        for v in ("p_raw", "p_cal", "p_cal_monotone"):
            for H in HS:
                R[f"{v}_{H}"] = [wide.loc[(a, b), (v, H)] for a, b in zip(R.scenario_id, R.node_id)]
        Fm = R[[f"p_cal_monotone_{H}" for H in HS]].to_numpy()
        base = np.array([[self.base_rates[H][tr] for H in HS] for tr in R.tier])
        G, rep = transform(Fm, base, probability_mode, R.tier, api_mode)
        R["active_at_t"] = R.node_id.isin(set(active_nodes))
        G[R.active_at_t.to_numpy()] = 0.0                                  # outside the risk set: handled as ongoing (Phase 5 recovery)
        for j, H in enumerate(HS):
            R[f"F_{H}"] = G[:, j]
        inc = np.diff(np.c_[np.zeros(len(G)), G], axis=1)
        for j, lab in enumerate(["p_1_7", "p_8_14", "p_15_30", "p_31_60"]):
            R[lab] = inc[:, j]
        R["p_none_60"] = 1 - G[:, -1]
        Ft = F.copy(); Ft.index = R.index
        q = self.type_model.predict_proba(Ft) if use_type_model else self._hist_types(R)
        q = q.copy()
        nl = ob["nodes_v2"].set_index(["scenario_id", "node_id"]).n_links
        no_line = np.array([(tr == "manufacturer") and nl.get((a, b), 0) == 0 for a, b, tr in zip(R.scenario_id, R.node_id, R.tier)])
        if no_line.any():                                                   # discontinuation needs a product line to stop
            q.loc[no_line, "discontinuation"] = 0.0
            q.loc[no_line] = q.loc[no_line].div(q.loc[no_line].sum(1), axis=0)
        for k in TYPES:
            R[f"q_{k}"] = q[k].to_numpy()
        R["model_version"] = pr.model_version.iloc[0]
        prov = fc.predict(tables, t)[["scenario_id", "node_id", "last_obs_operational", "last_obs_quality", "last_obs_financial", "last_obs_alert"]].drop_duplicates(["scenario_id", "node_id"])
        R = R.merge(prov, on=["scenario_id", "node_id"], how="left")
        return R, Ft, rep

    def _hist_types(self, R):
        q = pd.DataFrame(0.0, index=R.index, columns=TYPES)
        for tier in APPLICABLE:
            for k, v in self.type_model.freq[tier].items():
                q.loc[R.tier == tier, k] = v
        return q

    # ------------------------------------------------------------------ sampling
    def _draw_onset(self, rng, row):
        inc = np.array([row.p_1_7, row.p_8_14, row.p_15_30, row.p_31_60])
        if inc.sum() <= 0:
            return 30
        j = rng.choice(4, p=inc / inc.sum())
        lo, hi = [(1, 7), (8, 14), (15, 30), (31, 60)][j]
        return int(rng.integers(lo, hi + 1))

    def generate(self, tables, prediction_day, risk_forecaster, twin=None, n_scenarios=1000, seed=0, probability_mode="nominal",
                 api_mode="learned", simulate=True, correlation=True, use_type_model=True, impact_model=None, point_impact=False,
                 active_nodes=(), use_graph=True, bank=None):
        t = int(prediction_day)
        rng = np.random.default_rng(seed)
        R, Ft, rep = self.node_risk(tables, t, risk_forecaster, probability_mode, api_mode, active_nodes, use_type_model)
        im = impact_model or self.impact_model
        n = len(R)
        F60 = R.F_60.to_numpy()
        Q = R[[f"q_{k}" for k in TYPES]].to_numpy()
        P = F60[:, None] * Q                                                # unconditional within-60-day type probabilities
        rho = {k: (self.rho[k] if correlation else 0.0) for k in TYPES}
        S = np.zeros_like(P)
        for k, g in SHARED.items():
            S[:, TYPES.index(k)] = rho[k] * P[:, TYPES.index(k)]
        A = np.clip(F60 - S.sum(1), 0, 1)                                   # idiosyncratic occurrence probability
        idio_q = np.where((P - S).sum(1, keepdims=True) > 0, (P - S) / np.maximum((P - S).sum(1, keepdims=True), 1e-12), 0)
        groups = {k: R[g].to_numpy() for k, g in SHARED.items()}
        # impact draw banks per (node, type)
        Xb = []
        for i in range(n):
            for k in TYPES:
                if Q[i, TYPES.index(k)] > 0:
                    x = Ft.iloc[[i]].copy(); x["event_type"] = k; x["_i"] = i; Xb.append(x)
        Xb = pd.concat(Xb, ignore_index=True)
        nb = max(8, int(np.ceil(n_scenarios * 0.12)))
        draws = im.sample(Xb, nb, rng)
        if point_impact:                                                    # no-uncertainty ablation: every draw = median
            med = draws.groupby("row")[["severity", "log_duration"]].transform("median")
            draws[["severity", "log_duration"]] = med.to_numpy(); draws["duration"] = np.round(np.exp(draws.log_duration))
        bank_idx = {(int(Xb._i[r]), Xb.event_type[r]): g.reset_index(drop=True) for r, g in draws.groupby("row")}
        ptr = {key: 0 for key in bank_idx}

        def take(i, k):
            key = (i, k); g = bank_idx[key]; j = ptr[key] % len(g); ptr[key] += 1
            return g.iloc[j]

        links_of = {}
        if twin is not None:                                                # product lines are always needed (discontinuation);
            for nid in R.node_id:                                           # use_graph only hides API -> site propagation
                ex = exposure(twin, nid)
                links_of[nid] = ex if use_graph else dict(ex, sites=[nid] if ex["sites"] and nid in ex["sites"] else [], apis=[])
        rows, scen = [], []
        none_count = 0
        for d in range(n_scenarios):
            hit = {}                                                         # node index -> event dict
            root_id = 0
            for k, gcol in SHARED.items():
                kk = TYPES.index(k)
                for gval in np.unique(groups[k]):
                    mem = np.where(groups[k] == gval)[0]
                    s = S[mem, kk]
                    if s.max() <= 0:
                        continue
                    if rng.random() < s.max():
                        lead = mem[s.argmax()]
                        onset = self._draw_onset(rng, R.iloc[lead]); root_id += 1
                        shared_draw = take(lead, k)
                        for i in mem:
                            if rng.random() < S[i, kk] / s.max():
                                o = onset + (int(rng.integers(0, 8)) if k == "logistics_disruption" else 0)
                                dr = shared_draw if k == "natural_disaster" else take(i, k)
                                cand = dict(i=i, event_type=k, onset=min(o, 60), root_id=f"R{root_id}", shared=True, draw=dr)
                                if i not in hit or cand["onset"] < hit[i]["onset"]:
                                    hit[i] = cand
            for i in range(n):
                if A[i] > 0 and rng.random() < A[i]:
                    k = TYPES[rng.choice(len(TYPES), p=idio_q[i])] if idio_q[i].sum() > 0 else None
                    if k is None:
                        continue
                    root_id += 1
                    cand = dict(i=i, event_type=k, onset=self._draw_onset(rng, R.iloc[i]), root_id=f"R{root_id}", shared=False, draw=take(i, k))
                    if i not in hit or cand["onset"] < hit[i]["onset"]:
                        hit[i] = cand
            if not hit:
                none_count += 1
                continue
            sid = f"S{d:05d}"
            for i, c in hit.items():
                dr = c["draw"]; nid = R.node_id.iloc[i]
                ex = links_of.get(nid, dict(sites=[], apis=[], links=[], products=[]))
                link = None
                if c["event_type"] == "discontinuation" and ex["links"]:
                    link = int(ex["links"][rng.integers(0, len(ex["links"]))])
                rows.append(dict(scenario_id=sid, root_id=f"{sid}-{c['root_id']}", shared_root=c["shared"], node_id=nid, tier=R.tier.iloc[i],
                                 region=R.region.iloc[i], event_type=c["event_type"], onset_day=t + c["onset"], onset_offset=c["onset"],
                                 severity=float(dr.severity), duration=None if dr.permanent else float(dr.duration), permanent=bool(dr.permanent),
                                 theta_down=dr.get("theta_down"), theta_up=dr.get("theta_up"), reject_rate=dr.get("reject_rate"),
                                 leadtime_mult=dr.get("leadtime_mult"), link_id=link,
                                 exposed_sites="|".join(ex["sites"]), exposed_apis="|".join(ex["apis"]),
                                 exposed_products="|".join(map(str, ex["products"])) if c["event_type"] != "discontinuation" or link is None
                                 else str(twin["products"][twin["links"][link]["product"]]["product_id"])))
            scen.append(dict(scenario_id=sid, weight=1.0 / n_scenarios, is_no_disruption=False, n_events=len(hit),
                             n_roots=len({rows[-j - 1]["root_id"] for j in range(len(hit))})))
        events = pd.DataFrame(rows, columns=EVENT_COLS)
        sc = pd.DataFrame([dict(scenario_id="S_NONE", weight=none_count / n_scenarios, is_no_disruption=True, n_events=0, n_roots=0)] + scen)
        analytic_none = float(np.prod(1 - F60))
        meta = dict(version=VERSION, prediction_day=t, n_draws=n_scenarios, seed=seed, probability_mode=probability_mode, api_mode=api_mode,
                    correlation=correlation, use_type_model=use_type_model, point_impact=point_impact, use_graph=use_graph,
                    probability_model=R.model_version.iloc[0], impact_model=type(im).__name__ + ":" + getattr(im, "method", "?"),
                    type_model=getattr(self.type_model, "method", "?"), transform_report=rep,
                    weight_sum=float(sc.weight.sum()), no_disruption_weight=float(sc.weight.iloc[0]),
                    no_disruption_weight_independent_analytic=analytic_none, versions=self.versions)
        if simulate and twin is not None:
            twin = strip_twin(twin)
            base = run(twin, [])
            imp = []
            for sid, g in events.groupby("scenario_id", sort=False):
                if not use_graph:                                       # ablation: without the dependency graph an API-maker
                    g = g[g.tier != "api_supplier"]                     # disruption cannot be mapped to the sites it feeds
                if len(g) == 0:
                    continue
                out = run(twin, to_sim_events(g.to_dict("records"), twin))
                imp.append(dict(scenario_id=sid, **impact_metrics(out, base, twin, t)))
            if imp:
                sc = sc.merge(pd.DataFrame(imp), on="scenario_id", how="left")
            num = ["unmet_frac", "unmet_frac_critical", "shortage_product_days", "products_short", "lines_impaired", "sites_impaired",
                   "max_inventory_depletion", "delivery_shortfall", "api_availability_drop"]
            for c in num:                                               # scenarios with nothing simulated (no-disruption, or only
                if c not in sc:                                         # events hidden by an ablation) have zero modelled impact
                    sc[c] = 0.0
                sc[c] = sc[c].fillna(0.0)
            sc["impaired_sites"] = sc.get("impaired_sites", pd.Series("", index=sc.index)).fillna("")
        return ScenarioResult(sc, events, R, meta)
