"""
Train Agent 2's learned diagnosis head: at the decision day, predict the disruption's duration (quantiles 25/50/75 %)
and severity from OBSERVABLE early signals of the affected supplier links + causes reported in alerts.
Trained on the TRAIN split (decision day = event start + a detection delay drawn from the Early Warning Agent's
delays on VAL), evaluated on VAL against the cause-conditioned prior used before.
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mapsc.features as F  # noqa: E402
from mapsc.agents.diagnosis import CAUSES, DiagnosisAgent, diag_features  # noqa: E402

Q = (0.25, 0.5, 0.75)


def val_delays():
    sc = np.load("results/exp1_val_scores.npz"); meta = pd.read_parquet("results/val_link_meta.parquet")
    thr = json.load(open("results/exp1_early_warning.json"))["thresholds"]["link"]["agent1_signals+alerts"]
    ev = pd.read_parquet("data/val/events.parquet"); ev = ev[(ev.category == "supply") & ev.in_horizon]
    key = {(s, l): i for i, (s, l) in enumerate(zip(meta.scenario_id, meta.link_id))}
    out = []
    for e in ev.itertuples():                      # decision day = FIRST alarm over the disruption's links
        ds = []
        for l in json.loads(e.affected_links):
            w = sc["link_risk"][key[(e.scenario_id, l)], max(e.start_day - 14, 0):e.start_day + 121] >= thr
            if w.any():
                ds.append(int(np.argmax(w)) - min(14, e.start_day))
        if ds:
            out.append(min(ds))
    return np.array(out)


def collect(d, rng, delays):
    ev = d["events"]; ev = ev[(ev.start_day >= 30) & (ev.start_day <= 600)]
    X, Y = [], []
    for e in ev.itertuples():
        t_d = int(np.clip(e.start_day + rng.choice(delays), 1, 729))
        f = diag_features(d, e.scenario_id, json.loads(e.affected_links), t_d)
        if f is None:
            continue
        X.append(f); Y.append((np.log1p((e.end_day if e.end_day == e.end_day else 730) - e.start_day), e.severity, e.event_type))
    return X, Y


def main():
    delays = val_delays(); rng = np.random.default_rng(0)
    print("val detection delays: median", np.median(delays))
    X, Y = [], []
    n = len(os.listdir("data/train/link_daily"))
    for k in range(n):
        F.SHARD = k
        d = F.build_split("data", "train")
        x, y = collect(d, rng, delays); X += x; Y += y
        print("shard", k, len(X), flush=True)
    F.SHARD = None
    X = np.array(X, np.float32); ld = np.array([y[0] for y in Y]); sv = np.array([y[1] for y in Y])
    models = {f"dur_q{int(q * 100)}": HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                                                     random_state=0).fit(X, ld) for q in Q}
    models["severity"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, sv)
    pickle.dump(models, open("results/diagnosis_head.pkl", "wb"))
    # ---- evaluate on VAL vs the cause-conditioned prior ----
    dv = F.cache("data", "val"); Xv, Yv = collect(dv, np.random.default_rng(1), delays)
    Xv = np.array(Xv, np.float32); ldv = np.array([y[0] for y in Yv]); svv = np.array([y[1] for y in Yv])
    prior = DiagnosisAgent(pd.read_parquet("data/train/events.parquet"))
    durv = np.expm1(ldv)
    pq50 = np.expm1(models["dur_q50"].predict(Xv)); psev = models["severity"].predict(Xv)
    lo, hi = np.expm1(models["dur_q25"].predict(Xv)), np.expm1(models["dur_q75"].predict(Xv))
    prior_med = np.array([prior.dur_q["unknown"][1]] * len(Yv))
    prior_sev = np.array([prior.sev_prior["unknown"]] * len(Yv))
    res = dict(n_val=len(Yv), duration_MAE_learned=float(np.abs(pq50 - durv).mean()), duration_MAE_prior=float(np.abs(prior_med - durv).mean()),
               duration_medAE_learned=float(np.median(np.abs(pq50 - durv))), duration_medAE_prior=float(np.median(np.abs(prior_med - durv))),
               duration_50pct_interval_coverage=float(((durv >= lo) & (durv <= hi)).mean()),
               severity_MAE_learned=float(np.abs(psev - svv).mean()), severity_MAE_prior=float(np.abs(prior_sev - svv).mean()),
               severity_corr_learned=float(np.corrcoef(psev, svv)[0, 1]))
    json.dump(res, open("results/diagnosis_head_val.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
