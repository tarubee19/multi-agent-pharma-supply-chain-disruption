"""
Phase 3 experiment: train, calibrate (val only), select (val only), then evaluate once on test and OOD splits.

    python experiments/v2_p3_build_tables.py      # prediction tables (cache/v2p3)
    python experiments/v2_p3_forecasting.py       # models, metrics, predictions, figures

Stages cache their outputs (results/v2/models, cache/v2p3/preds_*), so a rerun resumes.
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.forecast import calibration as cal  # noqa: E402
from mapsc.forecast import evaluate as ev  # noqa: E402
from mapsc.forecast import train as tr  # noqa: E402
from mapsc.forecast.dataset import build_table, feature_columns  # noqa: E402
from mapsc.forecast.features import feature_dictionary, feature_family  # noqa: E402
from mapsc.forecast.interpret import family_groups, permutation_importance  # noqa: E402
from mapsc.forecast.labels import HORIZONS, build_node_labels  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402

SMOKE = bool(os.environ.get("P3_SMOKE"))
OUT = "/tmp/p3smoke" if SMOKE else "results/v2"; MOD = f"{OUT}/models"; PRED = f"{OUT}/phase3_predictions"; CACHE = "cache/v2p3"
for d in (MOD, PRED):
    os.makedirs(d, exist_ok=True)
EVAL_SPLITS = ["test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
M = json.load(open(f"{OUT}/phase3_metrics.json")) if os.path.exists(f"{OUT}/phase3_metrics.json") else {}


def save_metrics():
    json.dump(M, open(f"{OUT}/phase3_metrics.json", "w"), indent=1, default=float)


def tab(split):
    d = build_table("data_v2", split)[0]
    if SMOKE:
        keep = sorted(d.scenario_id.unique())[:40]
        d = d[d.scenario_id.isin(keep)].reset_index(drop=True)
    return d


# Training rows: biweekly prediction days (t = 6 mod 14) of ALL train networks - memory limit of this 7 GB machine
# (sklearn copies the matrix to float64 several times). Validation / test / OOD use every weekly prediction day.
TR = tab("train"); TR = TR[TR.t % 14 == 6].reset_index(drop=True)
for c in ("scenario_id", "node_id", "split"):
    TR[c] = TR[c].astype("category")
VA, VS = tab("val"), tab("val_stress")
COLS = feature_columns(TR)
LR_ROWS, RF_ROWS = len(TR), min(300_000, len(TR))
FAM = {c: feature_family(c) for c in COLS}
json.dump(feature_dictionary(COLS), open(f"{OUT}/phase3_feature_dictionary.json", "w"), indent=1)
rng = np.random.default_rng(0)
sub_lr = np.sort(rng.choice(len(TR), min(LR_ROWS, len(TR)), replace=False)); sub_rf = np.sort(rng.choice(len(TR), RF_ROWS, replace=False))

CANDIDATES = {   # family -> list of (config name, factory)
    "logistic": [(f"lr_C{C}", (lambda C=C: tr.logistic(COLS, C=C))) for C in (0.01, 0.1, 1.0)],
    "hgb": [("hgb_l31", lambda: tr.hgb(COLS, leaves=31, min_leaf=200)), ("hgb_l63", lambda: tr.hgb(COLS, leaves=63, min_leaf=500))],
    "random_forest": [("rf_100", lambda: tr.random_forest(COLS))],
    "lightgbm": [("lgb_l31", lambda: tr.lightgbm(COLS, leaves=31)), ("lgb_l63", lambda: tr.lightgbm(COLS, leaves=63, lr=0.03))],
}


def rows_for(df, H):
    return (df[f"y{H}"] >= 0).to_numpy()


def get_model(H, name, factory, X, y, cols=None):
    f = f"{MOD}/H{H}/{name}.joblib"
    if os.path.exists(f):
        return joblib.load(f)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    t = time.time(); m = factory(); tr.fit(m, X, y, cols or COLS); joblib.dump(m, f, compress=3)
    log(f"fit H{H} {name} rows={len(X)} {time.time() - t:.0f}s")
    return m


# ======================================================================= stage 1: train + tune + calibrate (val only)
SEL = {}
for H in HORIZONS:
    trm, vam, vsm = rows_for(TR, H), rows_for(VA, H), rows_for(VS, H)
    Xtr, ytr = TR[trm], TR.loc[trm, f"y{H}"].to_numpy(); Xva, yva = VA[vam], VA.loc[vam, f"y{H}"].to_numpy()
    Xvs, yvs = VS[vsm], VS.loc[vsm, f"y{H}"].to_numpy(); gva = Xva.scenario_id.to_numpy()
    mh = M.setdefault(f"H{H}", {})
    base = tr.BaseRate().fit(Xtr, ytr); joblib.dump(base, f"{MOD}/H{H}_base_rate.joblib") if os.path.isdir(MOD) else None
    fams = {"base_rate": ("base_rate", base)}
    tuning = {}
    for fam, confs in CANDIDATES.items():
        best = None
        for name, fac in confs:
            idx = sub_lr if fam == "logistic" else sub_rf if fam == "random_forest" else None
            if idx is not None:
                keep = trm[idx]; Xs, ys = TR.iloc[idx[keep]], TR[f"y{H}"].to_numpy()[idx[keep]]
            else:
                Xs, ys = Xtr, ytr
            m = get_model(H, name, fac, Xs, ys)
            pv = tr.proba(m, Xva, COLS); c = ev.core(yva, pv)
            tuning[name] = c
            if best is None or c["log_loss"] < tuning[best[0]]["log_loss"]:
                best = (name, m)
        fams[fam] = best
    mh["tuning_val"] = tuning
    # calibration + selection metrics on val (out-of-fold calibrated), plus val-stress robustness
    selrows, cals = {}, {}
    for fam, (name, m) in fams.items():
        pv = tr.proba(m, Xva, COLS) if fam != "base_rate" else m.predict_proba(Xva)[:, 1]
        cobj, crep = cal.select(pv, yva, gva)
        # out-of-fold calibrated val predictions with the chosen method (for honest val metrics)
        ug = np.unique(gva); half = set(np.random.default_rng(0).choice(ug, len(ug) // 2, replace=False)); A = np.isin(gva, list(half))
        oof = np.empty(len(pv))
        for a, b in ((A, ~A), (~A, A)):
            oof[b] = cal.Calibrator(cobj.method).fit(pv[a], yva[a]).predict(pv[b])
        full_raw, full_cal = ev.full(yva, pv), ev.full(yva, oof)
        bud = ev.budget(Xva, oof, yva)
        ps = cobj.predict(tr.proba(m, Xvs, COLS) if fam != "base_rate" else m.predict_proba(Xvs)[:, 1])
        stress = ev.core(yvs, ps)
        bs = ev.cluster_bootstrap(gva, yva, {fam: oof}, B=100, metrics=("auprc",))
        selrows[fam] = dict(config=name, calibration=crep, val_raw=full_raw, val_cal_oof=full_cal, val_budget=bud, val_stress=stress,
                            val_auprc_boot_sd=bs[fam]["auprc"]["sd"])
        cals[fam] = cobj
        log(f"H{H} {fam:14s} {name:10s} val AUROC {full_raw['auroc']:.3f} AUPRC {full_raw['auprc']:.4f} LL {full_cal['log_loss']:.4f} "
            f"ECE {full_cal['ece_q15']:.4f} cal={crep['chosen']} stress AUPRC {stress['auprc']:.4f}")
    # ---- multi-criteria selection (validation only; base rate is a reference, not a candidate)
    cand = [f for f in selrows if f != "base_rate"]
    crit = {"auprc": (lambda r: -r["val_cal_oof"]["auprc"]), "log_loss": (lambda r: r["val_cal_oof"]["log_loss"]),
            "brier": (lambda r: r["val_cal_oof"]["brier"]), "ece": (lambda r: r["val_cal_oof"]["ece_q15"]),
            "recall_top5": (lambda r: -r["val_budget"]["top5pct"]["recall"]), "stress_auprc": (lambda r: -r["val_stress"]["auprc"]),
            "stress_log_loss": (lambda r: r["val_stress"]["log_loss"]), "stability_sd": (lambda r: r["val_auprc_boot_sd"])}
    best_ece = min(selrows[f]["val_cal_oof"]["ece_q15"] for f in cand)
    eligible = [f for f in cand if selrows[f]["val_cal_oof"]["ece_q15"] <= 2 * best_ece + 1e-4]
    ranks = {f: [] for f in eligible}
    for k, fn in crit.items():
        order = sorted(eligible, key=lambda f: fn(selrows[f]))
        for i, f in enumerate(order):
            ranks[f].append(i + 1)
    simplicity = {"logistic": 0, "hgb": 1, "lightgbm": 2, "random_forest": 3}
    chosen = min(eligible, key=lambda f: (np.mean(ranks[f]), simplicity[f]))
    mh["selection"] = dict(rows=selrows, mean_rank={f: float(np.mean(v)) for f, v in ranks.items()}, excluded_by_ece=sorted(set(cand) - set(eligible)),
                           chosen=chosen, criteria=list(crit))
    pv_sel = cals[chosen].predict(tr.proba(fams[chosen][1], Xva, COLS))
    thr = float(np.quantile(pv_sel, 0.95))                         # 5 alerts per 100 eligible node-days, frozen on val
    mh["threshold_val_5per100"] = thr
    mh["val_reliability_selected"] = ev.reliability(yva, pv_sel)
    SEL[H] = dict(fams=fams, cals=cals, chosen=chosen, thr=thr)
    joblib.dump(dict(cals=cals, thr=thr, chosen=chosen, configs={f: v[0] for f, v in fams.items()}), f"{MOD}/H{H}_selection.joblib")
    log(f"H{H} SELECTED {chosen} mean ranks {mh['selection']['mean_rank']}")
    save_metrics()
    del Xtr, Xva, Xvs

# ---- save the Phase-4 interface (selected model per horizon)
fc = RiskForecaster({H: SEL[H]["fams"][SEL[H]["chosen"]][1] for H in HORIZONS}, {H: SEL[H]["cals"][SEL[H]["chosen"]] for H in HORIZONS}, COLS,
                    {H: M[f"H{H}"]["val_reliability_selected"] for H in HORIZONS}, "pharmanet-v2-phase3-" + "-".join(f"H{H}{SEL[H]['chosen']}" for H in HORIZONS),
                    {H: SEL[H]["thr"] for H in HORIZONS})
fc.save(f"{MOD}/selected")
manifest = json.load(open("mapsc/sim2/MANIFEST_v2_content.json"))
import hashlib  # noqa: E402
json.dump(dict(seed=tr.SEED, prediction_days="eval: 6..727 step 7; train: 6..720 step 14", train_rows_total=len(TR), lr_rows=LR_ROWS, rf_rows=RF_ROWS, feature_count=len(COLS),
               data_manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
               splits=dict(train="data_v2/train (2000 networks)", val="data_v2/val (400)", test="data_v2/test (400)",
                           ood=EVAL_SPLITS[1:]), selected={H: SEL[H]["chosen"] for H in HORIZONS},
               configs={H: {f: v[0] for f, v in SEL[H]["fams"].items()} for H in HORIZONS}),
          open(f"{MOD}/config.json", "w"), indent=1)

# ======================================================================= stage 2: evaluate once on test + OOD
lab_on = {sp: build_node_labels("data_v2", sp)["onsets"] for sp in EVAL_SPLITS}
if SMOKE:
    EVAL_SPLITS = EVAL_SPLITS[:2]
for sp in EVAL_SPLITS:
    D = tab(sp)
    out = M.setdefault("eval", {}).setdefault(sp, {})
    preds = []
    for H in HORIZONS:
        m_ = rows_for(D, H); X = D[m_]; y = X[f"y{H}"].to_numpy(); g = X.scenario_id.to_numpy()
        r = out.setdefault(f"H{H}", {})
        P = {}
        for fam, (name, m) in SEL[H]["fams"].items():
            pr = tr.proba(m, X, COLS) if fam != "base_rate" else m.predict_proba(X)[:, 1]
            pc = SEL[H]["cals"][fam].predict(pr)
            P[fam] = pc
            r[fam] = dict(config=name, raw=ev.full(y, pr), cal=ev.full(y, pc), budget=ev.budget(X, pc, y),
                          threshold=ev.at_threshold(pc, y, SEL[H]["thr"]) if fam == SEL[H]["chosen"] else None)
            preds.append(X[["scenario_id", "node_id", "tier", "region", "t", f"y{H}"]].rename(columns={f"y{H}": "y"})
                         .assign(horizon=H, model=fam, p_raw=pr.astype(np.float32), p_cal=pc.astype(np.float32)))
        if sp in ("test",) or sp.startswith("test_ood"):
            B = 200 if sp == "test" else 100
            r["bootstrap"] = ev.cluster_bootstrap(g, y, P, B=B)
        ch = SEL[H]["chosen"]; pc = P[ch]
        r["selected"] = ch
        r["reliability_selected"] = ev.reliability(y, pc)
        r["within_node_auroc_selected"] = ev.within_node_auroc(X, pc, y) if sp == "test" else None
        # subgroup analysis (retrospective; event type / pathway are NOT inputs)
        sg = {}
        for tier_, gi in X.groupby("tier").groups.items():
            ii = X.index.get_indexer(gi); sg[f"tier={tier_}"] = ev.core(y[ii], pc[ii]) if y[ii].any() else None
            if sg[f"tier={tier_}"]:
                sg[f"tier={tier_}"]["budget"] = ev.budget(X.iloc[ii], pc[ii], y[ii])
        for reg_, gi in X.groupby("region").groups.items():
            ii = X.index.get_indexer(gi); sg[f"region={reg_}"] = ev.core(y[ii], pc[ii]) if 0 < y[ii].sum() < len(ii) else None
        miss = X["otif_rate__never"].to_numpy() + X["batch_reject_rate__n90"].eq(0).to_numpy()
        for lvl, mm in (("low_missingness", miss == 0), ("high_missingness", miss > 0)):
            sg[lvl] = ev.core(y[mm], pc[mm]) if 0 < y[mm].sum() < mm.sum() else None
        r["subgroups_selected"] = sg
        log(f"eval {sp} H{H} " + " ".join(f"{f}:{r[f]['cal']['auprc']:.4f}/{r[f]['cal']['auroc']:.3f}" for f in SEL[H]["fams"]))
    # event-level lead time with the H60 selected model (val-frozen threshold) + by event type and pathway
    H = 60; m_ = rows_for(D, H) | (D.y7 >= 0); X = D[m_]
    pc = SEL[H]["cals"][SEL[H]["chosen"]].predict(tr.proba(SEL[H]["fams"][SEL[H]["chosen"]][1], X, COLS))
    lt = ev.lead_times(X, pc, SEL[H]["thr"], lab_on[sp])
    evs = pd.read_parquet(f"data_v2/{sp}/events.parquet")
    o = lab_on[sp]
    ldf = pd.DataFrame(lt)
    out["lead_time_H60"] = ev.lead_summary(lt)
    out["lead_time_H60_by_type"] = {k: ev.lead_summary(g.to_dict("records")) for k, g in ldf.groupby("type")}
    out["lead_values_H60"] = [x if x == x else None for x in ldf["lead"].tolist()]
    pd.concat(preds).to_parquet(f"{PRED}/{sp}.parquet", index=False)
    save_metrics()

# ======================================================================= stage 3: ablations (HGB, fixed best config)
ABL = {"A_base_rate": None, "B_network": ["network"], "C_operational": ["operational"], "D_quality_financial": ["quality", "financial"],
       "E_external": ["external_forecast", "external_index"], "F_alerts": ["alerts"],
       "G_numeric_signals": ["operational", "quality", "financial", "external_index", "external_forecast"],
       "H_all": "all", "I_all_minus_network": "-network", "J_all_minus_quality_financial": "-quality-financial",
       "K_all_minus_external": "-external_forecast-external_index", "L_all_minus_alerts": "-alerts",
       "N_numeric_plus_network_no_alerts_no_forecasts": ["network", "operational", "quality", "financial", "external_index"]}


def abl_cols(spec):
    if spec == "all":
        return COLS
    if isinstance(spec, str):
        drop = set(spec.strip("-").split("-"))
        return [c for c in COLS if FAM[c] not in drop]
    return [c for c in COLS if FAM[c] in spec]


te = tab("test")
for H in HORIZONS:
    keys = list(ABL) if H == 30 else ["A_base_rate", "H_all", "L_all_minus_alerts", "N_numeric_plus_network_no_alerts_no_forecasts", "B_network"]
    best_hgb = SEL[H]["fams"]["hgb"][0]
    leaves = 31 if best_hgb == "hgb_l31" else 63
    trm, vam, tem = rows_for(TR, H), rows_for(VA, H), rows_for(te, H)
    Xtr, ytr = TR[trm], TR.loc[trm, f"y{H}"].to_numpy(); Xva, yva = VA[vam], VA.loc[vam, f"y{H}"].to_numpy()
    Xte, yte = te[tem], te.loc[tem, f"y{H}"].to_numpy()
    A = M.setdefault("ablation", {}).setdefault(f"H{H}", {})
    P = {}
    for k in keys:
        if k in A and k != "H_all":
            continue
        if ABL[k] is None:
            m = tr.BaseRate().fit(Xtr, ytr); pv = m.predict_proba(Xva)[:, 1]; pt = m.predict_proba(Xte)[:, 1]; cols = []
        else:
            cols = abl_cols(ABL[k])
            m = get_model(H, f"abl_{k}", lambda cols=cols: tr.hgb(cols, leaves=leaves, min_leaf=200 if leaves == 31 else 500), Xtr, ytr, cols)
            pv = tr.proba(m, Xva, cols); pt = tr.proba(m, Xte, cols)
        c = cal.Calibrator("platt").fit(pv, yva)
        P[k] = c.predict(pt)
        A[k] = dict(n_features=len(cols), val=ev.core(yva, c.predict(pv)), test=ev.full(yte, P[k]), test_budget=ev.budget(Xte, P[k], yte),
                    within_node_auroc_test=ev.within_node_auroc(Xte, P[k], yte) if k in ("B_network", "H_all", "L_all_minus_alerts") else None)
        log(f"ablation H{H} {k:45s} test AUPRC {A[k]['test']['auprc']:.4f} AUROC {A[k]['test']['auroc']:.3f}")
    if len(P) > 1:
        A["bootstrap_test_paired"] = ev.cluster_bootstrap(Xte.scenario_id.to_numpy(), yte, P, B=100, metrics=("auprc", "brier"))
    save_metrics()

# ======================================================================= stage 4: chronological check (H=30, embargo)
H = 30
trc = TR[(TR.t + H < 365) & (TR[f"y{H}"] >= 0)]; tec = te[(te.t >= 365) & (te[f"y{H}"] >= 0)]
vac = VA[(VA.t + H < 365) & (VA[f"y{H}"] >= 0)]
m = get_model(H, "chrono_hgb", lambda: tr.hgb(COLS, leaves=31, min_leaf=200), trc, trc[f"y{H}"].to_numpy())
c = cal.Calibrator("platt").fit(tr.proba(m, vac, COLS), vac[f"y{H}"].to_numpy())
M["chronological_H30"] = dict(rule="train: train networks, t+30 < 365 ; calibrate: val networks, t+30 < 365 ; test: test networks, t >= 365",
                              train_rows=len(trc), test_rows=len(tec), test=ev.full(tec[f"y{H}"].to_numpy(), c.predict(tr.proba(m, tec, COLS))))
log("chronological", M["chronological_H30"]["test"]["auprc"])
save_metrics()

# ======================================================================= stage 5: interpretation + error analysis (val / test)
H = 30; ch = SEL[H]["chosen"]; model = SEL[H]["fams"][ch][1]
vam = rows_for(VA, H); Xv = VA[vam].sample(min(80_000, int(vam.sum())), random_state=0); yv = Xv[f"y{H}"].to_numpy()
base_imp, fam_imp = permutation_importance(model, Xv, yv, COLS, family_groups(COLS), repeats=3)
_, feat_imp = permutation_importance(model, Xv, yv, COLS, None, repeats=1)
top = sorted(feat_imp.items(), key=lambda kv: -kv[1]["auprc_drop"])[:25]
tem = rows_for(te, H); Xt = te[tem].copy(); Xt["p"] = SEL[H]["cals"][ch].predict(tr.proba(model, Xt, COLS))
fp = Xt[Xt[f"y{H}"] == 0].nlargest(8, "p"); fn = Xt[Xt[f"y{H}"] == 1].nsmallest(8, "p")
show = ["scenario_id", "node_id", "tier", "t", "p", "days_to_onset"] + [c for c, _ in top[:8]]
M["interpretation_H30"] = dict(model=ch, base_val=base_imp, family_importance=fam_imp, top_features=dict(top),
                               high_risk_no_disruption=fp[show].to_dict("records"), disruptions_with_low_risk=fn[show].to_dict("records"))
save_metrics()
log("done")
