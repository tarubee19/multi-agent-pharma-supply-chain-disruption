"""
Experiment 2 (Stage 0 reproduction + Agent 2): does PIML estimate the disruption window, severity and recovery
better and more physically consistently than data-driven estimates?

Episodes: (manufacturer-capacity supply event x affected supplier link) with exactly one such event on that link
(quality_failure, regulatory_action, natural_disaster). Retrospective setting (the paper's): the whole series is used.
A calibration offset (receipt-impact lag -> true onset) is learned on VAL and applied to TEST (same for all methods).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc import piml  # noqa: E402
from mapsc.features import T, _ffill, _grid, _read  # noqa: E402

WIN = 330
CAP_EVENTS = ("quality_failure", "regulatory_action", "natural_disaster")


def episodes(root, split, max_eps=None):
    ev = pd.read_parquet(f"{root}/{split}/events.parquet")
    ev = ev[(ev.category == "supply") & ev.in_horizon & ev.event_type.isin(CAP_EVENTS)]
    links = pd.read_parquet(f"{root}/{split}/links.parquet")
    nodes = pd.read_parquet(f"{root}/{split}/nodes.parquet").set_index(["scenario_id", "node_id"])
    rows = []
    for e in ev.itertuples():
        hit = set(json.loads(e.hit_nodes))
        for l in json.loads(e.affected_links):
            L = links[(links.scenario_id == e.scenario_id) & (links.link_id == l)].iloc[0]
            if L.manufacturer in hit:
                rows.append(dict(scenario_id=e.scenario_id, link_id=l, event_id=e.event_id, type=e.event_type,
                                 start=e.start_day, end=e.end_day if e.end_day == e.end_day else np.nan,
                                 censored=bool(e.censored), severity=e.severity, nominal=L.nominal_daily,
                                 lead=int(L.transit_days + 3), qc=L.qc_release_days,
                                 fg=float(nodes.loc[(e.scenario_id, L.manufacturer)].fg_stock_days)))
    E = pd.DataFrame(rows)
    E = E[E.groupby(["scenario_id", "link_id"]).event_id.transform("count") == 1]   # one capacity event per link
    E = E[(E.start > 130) & (E.start < T - 90)].reset_index(drop=True)
    if max_eps:
        E = E.sample(min(max_eps, len(E)), random_state=0).reset_index(drop=True)
    ld = _read(root, split, "link_daily", ["scenario_id", "link_id", "day", "orders_obs", "receipts_obs", "outstanding_obs"])
    ld = ld.merge(E[["scenario_id", "link_id"]], on=["scenario_id", "link_id"])
    G, meta = _grid(ld, "link_id", ["orders_obs", "receipts_obs", "outstanding_obs"])
    E = meta.merge(E, on=["scenario_id", "link_id"], how="left")
    G = {k: _ffill(v) for k, v in G.items()}
    # retrospective episode window (the paper's setting): WIN days containing the event at an unknown position
    rng = np.random.default_rng(1)
    w0 = np.clip(E.start.to_numpy() - rng.integers(30, 121, len(E)), 0, T - WIN)
    idx = w0[:, None] + np.arange(WIN)[None, :]
    G = {k: np.take_along_axis(v, idx, 1) for k, v in G.items()}
    for c in ["start", "end"]:
        E[c] = E[c] - w0
    E["w0"] = w0
    # observability filter: the buyer must actually be ordering from this supplier before the event
    pre = np.array([G["orders_obs"][i, :max(int(E.start[i]), 1)].mean() for i in range(len(E))]) / E.nominal.to_numpy()
    keep = pre >= 0.3
    E["n_unobservable_dropped"] = int((~keep).sum())
    E = E[keep].reset_index(drop=True); G = {k: v[keep] for k, v in G.items()}
    E["end"] = np.where(E.end >= WIN, np.nan, E.end)
    E["censored"] = E.censored | E.end.isna()
    return E, G


def run(E, G):
    lam, r, R, b = piml.prepare(G["orders_obs"], G["receipts_obs"], G["outstanding_obs"], E.nominal.to_numpy(), E.lead.to_numpy())
    th = piml.threshold_baseline(r, R)
    init_ts = np.where(np.isnan(th["ts"]), WIN / 2, th["ts"]); init_te = np.where(np.isnan(th["te"]), init_ts + 60, th["te"])
    out = piml.fit(lam, r, R, b, init_ts, init_te, restarts=(0.0,), grid=list(range(20, WIN - 40, 40)))
    lamn, Rn, bn = lam.numpy(), R.numpy(), b.numpy()

    def pcr(c):  # physical consistency rate: capacity in [0,1] and backlog balance residual small
        rhat = Rn * c
        bhat = bn[:, :1] + np.cumsum(lamn - rhat, 1)
        ok = (c >= -1e-6) & (c <= 1 + 1e-6) & (np.abs(bhat - bn) / 30.0 <= 0.5)
        return ok.mean(1)
    step = np.ones_like(Rn)
    for i in range(len(E)):
        if not np.isnan(th["ts"][i]):
            step[i, int(th["ts"][i]):int(th["te"][i]) + 1] = 1 - th["sev"][i]
    res = dict(piml_ts=out["ts"], piml_te=out["te"], piml_sev=1 - out["floor"], piml_te_lo=out["te_lo"], piml_te_hi=out["te_hi"],
               thr_ts=th["ts"], thr_te=th["te"], thr_sev=th["sev"],
               pcr_piml=pcr(out["c"]), pcr_step=pcr(step), pcr_raw=pcr(th["ratio"]))
    return E.assign(**res)


def metrics(D, cal):
    rows = {}
    for m in ["piml", "thr"]:
        ok = ~np.isnan(D[f"{m}_ts"])
        ts = D[f"{m}_ts"] - cal[f"{m}_ts"]; te = D[f"{m}_te"] - cal[f"{m}_te"]
        un = ok & ~D.censored
        rows[m] = dict(detected=float(ok.mean()),
                       onset_MAE=float(np.abs(ts - D.start)[ok].mean()),
                       onset_medAE=float(np.median(np.abs(ts - D.start)[ok])),
                       onset_within_21d=float((np.abs(ts - D.start) <= 21)[ok].mean()),
                       duration_medAE=float(np.median(np.abs((te - ts) - (D.end - D.start))[un])),
                       duration_MAE=float(np.abs((te - ts) - (D.end - D.start))[un].mean()),
                       end_MAE=float(np.abs(te - D.end)[un].mean()),
                       severity_MAE=float(np.abs(np.where(ok, D[f"{m}_sev"], 0) - D.severity).mean()))
    rows["piml"]["PCR"] = float(D.pcr_piml.mean()); rows["thr"]["PCR"] = float(D.pcr_step.mean())
    rows["raw_ratio"] = dict(PCR=float(D.pcr_raw.mean()))
    un = ~D.censored
    lo = D.piml_te_lo - cal["piml_te"]; hi = D.piml_te_hi - cal["piml_te"]
    rows["piml"]["end_interval_coverage(+-14d)"] = float(((D.end >= lo - 14) & (D.end <= hi + 14))[un].mean())
    return rows


if __name__ == "__main__":
    root = "data"
    out = {}
    Ev, Gv = episodes(root, "val", 600)
    Dv = run(Ev, Gv)
    cal = {f"{m}_ts": float(np.nanmedian(Dv[f"{m}_ts"] - Dv.start)) for m in ["piml", "thr"]}
    cal.update({f"{m}_te": float(np.nanmedian((Dv[f"{m}_te"] - Dv.end)[~Dv.censored])) for m in ["piml", "thr"]})
    out["calibration_from_val"] = cal
    for sp in ["test", "test_ood_severe", "test_ood_noise"]:
        E, G = episodes(root, sp, 800)
        D = run(E, G)
        out[sp] = dict(n_episodes=len(D), **metrics(D, cal))
        out[sp]["by_type"] = {t: metrics(D[D.type == t].reset_index(drop=True), cal) for t in CAP_EVENTS if (D.type == t).sum() > 10}
        D.drop(columns=[]).to_parquet(f"results/exp2_{sp}_episodes.parquet")
        print(sp, json.dumps({k: v for k, v in out[sp].items() if k != "by_type"}, indent=1), flush=True)
    json.dump(out, open("results/exp2_piml_diagnosis.json", "w"), indent=1)
    print("calibration", cal)
