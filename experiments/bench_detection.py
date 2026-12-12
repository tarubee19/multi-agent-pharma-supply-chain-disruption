"""Detection / localisation comparison on val (spec §8, §18): B0, B1 (adapted and privileged), M1, M2, M3.

Configurations are chosen on the selection networks (val 0-19) under a false-alarm budget of 1 episode per node-year and
reported on val 200-259. Needs the Phase 7R traces from experiments/bench_evidence.py.

    python experiments/bench_detection.py
Output: results/benchmark/detection.json, results/benchmark/detection_events.csv
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapsc.benchmarks import data as D  # noqa: E402
from mapsc.benchmarks import detection_eval as E  # noqa: E402
from mapsc.benchmarks import hao as H  # noqa: E402
from mapsc.benchmarks.detectors import HaoBrintrupRecurrenceMAS, LocalThresholdDetector, MapscDetector  # noqa: E402

FINAL = D.SPLIT == "test"                          # spec §18.9: configurations are read from the val run, nothing is selected
SELECT = [] if FINAL else [D.sid("val", i) for i in range(0, 20)]
REPORT = [D.sid(D.SPLIT, i) for i in range(200, 260)]
BUDGET = 1.0                                       # false-alarm episodes per node-year
SERIES_GRID = list(itertools.product((20, 30, 40), (1, 3), (0.05, 0.10, 0.15)))       # L, m, rho
GRAPH_GRID = [dict(eta=e, theta=th, persist=k) for e, th, k in itertools.product((0.7, 0.9), (0.1, 0.5), (1, 2))]
_G = {}


def _init():
    ids = SELECT + REPORT
    tb = D.tables(D.SPLIT)
    tb = D.subset(tb, ids)
    graphs = {s: D.graph(tb, s) for s in ids}
    events, active = D.truth_events(D.SPLIT, ids, graphs)
    _G.update(ids=ids, tb=tb, graphs=graphs, active=active, events={s: [e for e in events if e["scenario_id"] == s] for s in ids})
    _G["hao"] = {v: HaoBrintrupRecurrenceMAS(D.SPLIT, ids, tb, graphs, v) for v in ("beat_adapted", "beat_oracle_inv")}
    _G["hao"]["beat_adapted_receipts"] = HaoBrintrupRecurrenceMAS(D.SPLIT, ids, tb, graphs, "beat_adapted", signal="receipts_obs")


def score(alerts, s):
    return E.score_network(alerts, _G["events"][s], _G["active"], _G["graphs"][s]["nodes"])


def hao_select_job(job):
    """One (variant, series configuration, network): similarity once, all graph configurations."""
    variant, (L, m, rho), s = job
    det = _G["hao"][variant]
    base = H.HaoConfig(L=L, m=m, rho=rho)
    sim = det.similarity(s, L, m, 1, rho)
    trig = det.triggers(sim, base)
    out = []
    for g in GRAPH_GRID:
        cfg = H.HaoConfig(L=L, m=m, rho=rho, **g)
        out.append(score(det.detect_and_localize(s, cfg, sim, trig), s))
    return job, out


def hao_report_job(job):
    variant, cfg, s = job
    det = _G["hao"][variant]
    cfg = H.HaoConfig(**cfg)
    sim = det.similarity(s, cfg.L, cfg.m, cfg.tau, cfg.rho)
    trig = det.triggers(sim, cfg)
    alerts = det.detect_and_localize(s, cfg, sim, trig)
    rows, fa = score(alerts, s)
    # warning-signal view: a node that triggered its own changepoint counts as implicated (secondary, spec §8)
    from mapsc.benchmarks.interfaces import Alert
    _, _, children, order = det.inputs(s)
    warn = []
    for r in H.assemble(sim, trig, children, order, D.HOOKS, cfg):
        sup = {n: 1.0 for n in r["triggered"]}
        sup.update({u: 2.0 for u, _ in r["edges"]})
        if sup:
            warn.append(Alert(s, r["day"], sup, dict(r["edges"])))
    wrows, wfa = score(warn, s)
    return job, rows, fa, wrows, wfa


def pick(results):
    """results: {key: summary}. Highest detection within the false-alarm budget, else fewest false alarms."""
    ok = {k: v for k, v in results.items() if v["false_episodes_per_node_year"] <= BUDGET}
    if ok:
        return max(ok, key=lambda k: (ok[k]["detection_rate"], ok[k]["edge_f1"])), True
    return min(results, key=lambda k: results[k]["false_episodes_per_node_year"]), False


def run_mapsc(arm, w, thr, ids):
    det = MapscDetector(_G["graphs"], arm, w=w, threshold=thr)
    rows, fas = [], []
    for s in ids:
        r, f = score(det.detect_and_localize(s), s)
        rows += r
        fas.append(f)
    return rows, fas


def main_final():
    """`test`: every configuration comes from results/benchmark/detection.json (val 0-19); nothing is selected here."""
    t0 = time.time()
    _init()
    val = json.load(open(os.path.join(D.OUT, "detection.json")))["methods"]
    out = dict(selection_networks="none (configurations frozen from the val run, val 0-19)", report_networks=f"{D.SPLIT} 200-259",
               budget_false_episodes_per_node_year=BUDGET, methods={}, curves={}, frozen_from_val={k: v["config"] for k, v in val.items()})
    event_rows = []

    def record(name, rows, fas, config, **extra):
        out["methods"][name] = dict(config=config, **E.summarise(rows, fas),
                                    false_episodes_by_network=[f["false_episodes"] for f in fas],
                                    node_years_by_network=[f["node_years"] for f in fas], **extra)
        for r in rows:
            event_rows.append(dict(method=name, **r))
        print(name, config, {k: round(v, 3) for k, v in out["methods"][name].items() if isinstance(v, float)},
              round(time.time() - t0), flush=True)

    thr_det = LocalThresholdDetector(D.SPLIT, _G["ids"], _G["tb"], q=val["local_threshold"]["config"]["quantile"])
    rows, fas = [], []
    for s in REPORT:
        r, f = score(thr_det.detect_and_localize(s), s)
        rows += r
        fas.append(f)
    record("local_threshold", rows, fas, val["local_threshold"]["config"])
    thresholds = np.unique(np.round(np.concatenate([np.linspace(0.01, 0.1, 19), np.linspace(0.11, 0.6, 25)]), 4))
    sens = json.load(open(os.path.join(D.OUT, "detection.json")))["evidence_weight_sensitivity"]
    for arm in ("M1", "M2", "M3"):
        c = val[arm]["config"]
        rows, fas = run_mapsc(arm, c["w"], c["threshold"], REPORT)
        record(arm, rows, fas, c, selection_within_budget=val[arm]["selection_within_budget"])
        out["curves"][arm] = []                          # operating curve at the val-chosen weight, whole threshold grid
        for t in thresholds:
            r, f = run_mapsc(arm, c["w"], float(t), REPORT)
            m = E.summarise(r, f)
            out["curves"][arm].append((float(t), m["false_episodes_per_node_year"], m["detection_rate"]))
        if arm != "M1":
            for fw in (0.5, 1.0):
                k = f"{arm}_w{fw}"
                r, f = run_mapsc(arm, fw, sens[k]["threshold"], REPORT)
                out.setdefault("evidence_weight_sensitivity", {})[k] = dict(threshold=sens[k]["threshold"], **E.summarise(r, f))
    with Pool(3, initializer=_init) as pool:
        for name in ("beat_adapted", "beat_adapted_receipts", "beat_adapted|literal_overlap", "beat_oracle_inv",
                     "beat_oracle_inv|literal_overlap"):
            v = name.split("|")[0]
            v = "beat_adapted" if v == "beat_adapted_receipts" else v
            variant_key = name.split("|")[0]
            c = val[name]["config"]
            rows, fas, wrows, wfas = [], [], [], []
            for _, r, f, wr, wf in pool.map(hao_report_job, [(variant_key, c, s) for s in REPORT]):
                rows += r
                fas.append(f)
                wrows += wr
                wfas.append(wf)
            record(name, rows, fas, c, selection_within_budget=val[name]["selection_within_budget"],
                   privileged=v == "beat_oracle_inv", warning_signal_view=E.summarise(wrows, wfas))
    out["runtime_s"] = time.time() - t0
    pd.DataFrame(event_rows).to_csv(os.path.join(D.OUT, "test_detection_events.csv"), index=False)
    json.dump(out, open(os.path.join(D.OUT, "test_detection.json"), "w"), indent=1, default=float)
    print("done", round(out["runtime_s"]))


def main():
    if FINAL:
        return main_final()
    t0 = time.time()
    _init()
    out = dict(selection_networks="val 0-19", report_networks="val 200-259", budget_false_episodes_per_node_year=BUDGET,
               methods={}, curves={})
    event_rows = []

    def record(name, rows, fas, config, **extra):
        out["methods"][name] = dict(config=config, **E.summarise(rows, fas),
                                    false_episodes_by_network=[f["false_episodes"] for f in fas],
                                    node_years_by_network=[f["node_years"] for f in fas], **extra)
        for r in rows:
            event_rows.append(dict(method=name, **r))
        print(name, config, {k: round(v, 3) for k, v in out["methods"][name].items() if isinstance(v, float)},
              round(time.time() - t0), flush=True)

    # ---- B0 (no tunable parameter beyond the paper's 5th percentile)
    thr_det = LocalThresholdDetector(D.SPLIT, _G["ids"], _G["tb"])
    rows, fas = [], []
    for s in REPORT:
        r, f = score(thr_det.detect_and_localize(s), s)
        rows += r
        fas.append(f)
    record("local_threshold", rows, fas, dict(quantile=0.05))
    # ---- M1-M3
    thresholds = np.unique(np.round(np.concatenate([np.linspace(0.01, 0.1, 19), np.linspace(0.11, 0.6, 25)]), 4))
    for arm in ("M1", "M2", "M3"):
        res = {}
        for w in ([0.0] if arm == "M1" else [0.0, 0.5, 1.0]):
            for thr in thresholds:
                rows, fas = run_mapsc(arm, w, float(thr), SELECT)
                res[(w, float(thr))] = E.summarise(rows, fas)
        (w, thr), within = pick(res)
        rows, fas = run_mapsc(arm, w, thr, REPORT)
        record(arm, rows, fas, dict(w=w, threshold=thr), selection_within_budget=within)
        curve = []
        for t in thresholds:
            rows, fas = run_mapsc(arm, w, float(t), REPORT)
            m = E.summarise(rows, fas)
            curve.append((float(t), m["false_episodes_per_node_year"], m["detection_rate"]))
        out["curves"][arm] = curve
        if arm != "M1":                                # same threshold with the evidence weight forced on
            for fw in (0.5, 1.0):
                best = pick({t: E.summarise(*run_mapsc(arm, fw, float(t), SELECT)) for t in thresholds})[0]
                rows, fas = run_mapsc(arm, fw, float(best), REPORT)
                out.setdefault("evidence_weight_sensitivity", {})[f"{arm}_w{fw}"] = dict(
                    threshold=float(best), **E.summarise(rows, fas))
    # ---- B1
    with Pool(3, initializer=_init) as pool:
        for variant in ("beat_adapted", "beat_oracle_inv"):
            jobs = [(variant, sc, s) for sc in SERIES_GRID for s in SELECT]
            acc = {}
            for (_, sc, _), res in pool.imap_unordered(hao_select_job, jobs, chunksize=2):
                for j, (rows, fa) in enumerate(res):
                    a = acc.setdefault((sc, j), ([], []))
                    a[0].extend(rows)
                    a[1].append(fa)
            summ = {k: E.summarise(*v) for k, v in acc.items()}
            (sc, j), within = pick(summ)
            cfg = dict(L=sc[0], m=sc[1], rho=sc[2], **GRAPH_GRID[j])
            names = [variant] + (["beat_adapted_receipts"] if variant == "beat_adapted" else [])
            for name in names + [f"{variant}|literal_overlap"]:
                v = name.split("|")[0]
                c = dict(cfg, overlap="literal") if "literal" in name else cfg
                rows, fas, wrows, wfas = [], [], [], []
                for _, r, f, wr, wf in pool.map(hao_report_job, [(v, c, s) for s in REPORT]):
                    rows += r
                    fas.append(f)
                    wrows += wr
                    wfas.append(wf)
                record(name, rows, fas, c, selection_within_budget=within, privileged=variant == "beat_oracle_inv",
                       warning_signal_view=E.summarise(wrows, wfas))
    out["runtime_s"] = time.time() - t0
    os.makedirs(D.OUT, exist_ok=True)
    pd.DataFrame(event_rows).to_csv(os.path.join(D.OUT, "detection_events.csv"), index=False)
    json.dump(out, open(os.path.join(D.OUT, "detection.json"), "w"), indent=1, default=float)
    print("done", round(out["runtime_s"]))


if __name__ == "__main__":
    main()
