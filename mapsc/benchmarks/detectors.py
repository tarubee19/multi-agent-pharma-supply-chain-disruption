"""sim2 detector adapters: B0 local threshold, B1 Hao (adapted / oracle inventory), M1-M3 MAPSC arms (spec §8, §18)."""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from . import data as D
from . import hao as H
from .interfaces import Alert, BaseEventDetector

MIN_HISTORY = 90


def pivot(df, key, value, T=D.T):
    """(scenario, key) -> daily array, NaN where missing."""
    out = {}
    for (s, k), g in df.groupby(["scenario_id", key], sort=False):
        x = np.full(T, np.nan)
        x[g.day.to_numpy()] = g[value].to_numpy(float)
        out[(s, k)] = x
    return out


def ffill_past(x):
    """Causal forward fill; days before the first observation stay NaN."""
    idx = np.where(np.isfinite(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


def observed_by_hook(x):
    """series[t] available on decision day t = value of day t-1 (days < t only)."""
    return np.concatenate([[np.nan], x[:-1]])


class LocalThresholdDetector(BaseEventDetector):
    """B0: buyer inventory of a product below the 5th percentile of its own past (spec §7.4)."""
    name = "local_threshold"

    def __init__(self, split, ids, tb, q=0.05):
        self.q = q
        inv = D.daily(split, "product_daily", ["scenario_id", "product_id", "day", "inventory_obs"], ids)
        self.inv = pivot(inv, "product_id", "inventory_obs")
        lk = tb["links"]
        self.links = {s: g for s, g in lk[lk.scenario_id.isin(ids)].groupby("scenario_id")}

    def breaches(self, x):
        """Days on which the value is below the q-quantile of all earlier observations."""
        out = np.zeros(len(x), bool)
        past = []
        import bisect
        for d, v in enumerate(x):
            if np.isfinite(v):
                if len(past) >= MIN_HISTORY and v < past[int(self.q * (len(past) - 1))]:
                    out[d] = True
                bisect.insort(past, float(v))
        return out

    def detect_and_localize(self, scenario_id):
        lk = self.links[scenario_id]
        hits = {p: self.breaches(self.inv[(scenario_id, p)]) for p in lk.product_id.unique()
                if (scenario_id, p) in self.inv}
        alerts = []
        for t in (int(x) for x in D.HOOKS if x >= 7):
            sup, ev = {}, []
            for p, h in hits.items():
                window = np.where(h[t - 7:t])[0]                      # days since the previous hook, all < t
                if len(window):
                    for m in lk.manufacturer[lk.product_id == p].unique():
                        sup[m] = sup.get(m, 0.0) + 1.0
                    ev.append((f"product_daily:{p}:inventory_obs", t - 7 + int(window[-1])))
            if sup:
                alerts.append(Alert(scenario_id, t, sup, {(m, D.BUYER): s for m, s in sup.items()}, evidence=ev))
        return alerts


class HaoBrintrupRecurrenceMAS(BaseEventDetector):
    """B1. variant "beat_adapted": per manufacturer, the buyer's own open orders (outstanding_obs) with that maker.
    variant "beat_oracle_inv": PRIVILEGED true stock of each manufacturer (finished goods + API on hand), days < t.
    API suppliers have no series in either variant. Series on decision day t use days < t only."""

    def __init__(self, split, ids, tb, graphs, variant="beat_adapted", signal="outstanding_obs"):
        assert variant in ("beat_adapted", "beat_oracle_inv")
        self.name, self.variant, self.graphs = variant, variant, graphs
        lk = tb["links"]
        lk = lk[lk.scenario_id.isin(ids)][["scenario_id", "link_id", "manufacturer"]]
        series = {}
        if variant == "beat_adapted":
            d = D.daily(split, "link_daily", ["scenario_id", "link_id", "day", signal], ids)
            per = pivot(d, "link_id", signal)
            for r in lk.itertuples():
                x = per.get((r.scenario_id, r.link_id))
                if x is not None:
                    k = (r.scenario_id, r.manufacturer)
                    series[k] = series.get(k, 0.0) + np.nan_to_num(ffill_past(x))
        else:
            d = D.privileged_daily(split, "link_daily", ["scenario_id", "link_id", "day", "true_fg_stock"], ids)
            d = d.merge(lk, on=["scenario_id", "link_id"]).groupby(["scenario_id", "manufacturer", "day"],
                                                                  as_index=False).true_fg_stock.sum()
            series = pivot(d, "manufacturer", "true_fg_stock")
            mm = pd.read_parquet(os.path.join(D.DATA, split, "mfr_molecule.parquet"),
                                 filters=[("scenario_id", "in", list(ids))])
            api = D.privileged_daily(split, "api_daily", ["scenario_id", "mm_id", "day", "true_api_on_hand"], ids)
            api = api.merge(mm[["scenario_id", "mm_id", "manufacturer"]], on=["scenario_id", "mm_id"])
            api = api.groupby(["scenario_id", "manufacturer", "day"], as_index=False).true_api_on_hand.sum()
            for k, x in pivot(api, "manufacturer", "true_api_on_hand").items():
                if k in series:
                    series[k] = series[k] + x
        self.series = {k: observed_by_hook(x) for k, x in series.items()}

    def inputs(self, sid):
        g = self.graphs[sid]
        series = {n: self.series[(sid, n)] for n in g["nodes"] if (sid, n) in self.series}
        peers = {1: g["mfr"], 0: g["api"]}
        children = {u: sorted(v for (a, v) in g["edges"] if a == u) for u in g["nodes"]}
        order = g["mfr"] + g["api"]
        return series, peers, children, order

    def similarity(self, sid, L, m, tau, rho):
        series, peers, _, _ = self.inputs(sid)
        return H.similarity_series(series, peers, D.HOOKS, L, m, tau, rho)

    def triggers(self, sim, cfg):
        means = {n: H.mean_similarity(S, k) for nodes, S in sim.values() for k, n in enumerate(nodes)}
        return H.trigger_table(means, len(D.HOOKS), cfg, 7)

    def detect_and_localize(self, scenario_id, cfg=None, sim=None, trig=None):
        cfg = cfg or H.HaoConfig()
        _, _, children, order = self.inputs(scenario_id)
        sim = sim if sim is not None else self.similarity(scenario_id, cfg.L, cfg.m, cfg.tau, cfg.rho)
        trig = trig if trig is not None else self.triggers(sim, cfg)
        alerts = []
        for r in H.assemble(sim, trig, children, order, D.HOOKS, cfg):
            if not r["edges"]:
                continue
            sup = {}
            for (u, _), s in r["edges"].items():
                sup[u] = max(sup.get(u, 0.0), s)
            alerts.append(Alert(scenario_id, r["day"], sup, dict(r["edges"]),
                                evidence=[(f"series:{n}", r["day"] - 1) for n in r["triggered"]]))
        return alerts


class MapscDetector(BaseEventDetector):
    """M1 (w=0, no confirmation), M2 (round-1 corroboration), M3 (final corroboration + ConfirmationAgent).
    Reads the traces written by experiments/bench_evidence.py from the frozen Phase 7R graph."""

    def __init__(self, graphs, arm="M1", w=0.0, threshold=0.1, trace_dir=None):
        assert arm in ("M1", "M2", "M3")
        self.name, self.arm, self.graphs = arm, arm, graphs
        self.w, self.threshold = (0.0 if arm == "M1" else w), threshold
        self.dir = trace_dir or os.path.join(D.CACHE, "evidence")
        self._cache = {}

    def trace(self, sid):
        if sid not in self._cache:
            self._cache[sid] = joblib.load(os.path.join(self.dir, f"{sid}.joblib"))
        return self._cache[sid]

    def scores(self, cycle):
        nc = cycle["ncorr_r1"] if self.arm == "M2" else cycle["ncorr"]
        return {n: p * (1.0 + self.w * nc.get(n, 0)) for n, p in cycle["p30"].items()}

    def detect_and_localize(self, scenario_id):
        g = self.graphs[scenario_id]
        alerts = []
        for c in self.trace(scenario_id):
            sc = self.scores(c)
            sup = {n: s for n, s in sc.items() if s >= self.threshold}
            status = "warning"
            if self.arm == "M3" and c["confirmed"]:
                for node, _, _ in c["confirmed"]:
                    hit = [n for n in g["nodes"] if n == node or f"REGION-{g['region'][n]}" == node]
                    for n in hit:
                        sup[n] = 1.0 + sc.get(n, 0.0)                # confirmed nodes rank above warnings
                        status = "confirmed"
            if not sup:
                continue
            edges = {(u, v): sup[u] for (u, v) in g["edges"] if u in sup}
            ev = []
            for n in sup:
                for e in c["evidence"].get(n, []):
                    if self.arm == "M3" or e["round"] == 1:
                        if self.arm != "M1":
                            ev.append((f"{n}:{e['id']}", e.get("observation_time")))
            alerts.append(Alert(scenario_id, c["t"], sup, edges, status=status, evidence=ev))
        return alerts
