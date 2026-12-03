"""
Phase 4 (part 1): event-type and impact models, their held-out / OOD evaluation, event-level downstream simulation,
and the saved ScenarioGenerator.

    python experiments/v2_p4_impact.py            -> results/v2/phase4/impact_metrics.json, results/v2/phase4/generator/
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.forecast import impact_evaluate as ie  # noqa: E402
from mapsc.forecast.dataset import build_table, feature_columns  # noqa: E402
from mapsc.forecast.event_type import TypeModel  # noqa: E402
from mapsc.forecast.impact_calibration import choose_spread, crossfit_coverage  # noqa: E402
from mapsc.forecast.impact_dataset import APPLICABLE, SEV_BINS, SEV_CATS, TYPES, build_impact_table, sev_cat  # noqa: E402
from mapsc.forecast.impact_models import QS, ImpactModel  # noqa: E402
from mapsc.forecast.scenario_adapter import impact_metrics, network_twin, run, to_sim_events  # noqa: E402
from mapsc.forecast.scenarios import ScenarioGenerator  # noqa: E402

OUT = "results/v2/phase4"; os.makedirs(OUT, exist_ok=True)
EVAL = ["test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
R = {}
save = lambda: json.dump(R, open(f"{OUT}/impact_metrics.json", "w"), indent=1, default=float)

COLS = feature_columns(build_table("data_v2", "val")[0])          # identical Phase 3 feature set (150 + tier/region)
D = {sp: build_impact_table("data_v2", sp) for sp in ["train", "val"] + EVAL}
for sp, (r, o, rep) in D.items():
    R.setdefault("dataset", {})[sp] = rep
tr, va = D["train"][0], D["val"][0]


def one_per_onset(rows, seed=0):
    """One prediction row per onset (random lead in [1, 60]) for sample-based distribution metrics."""
    rng = np.random.default_rng(seed)
    return rows.assign(_r=rng.random(len(rows))).sort_values("_r").drop_duplicates("onset_key").drop(columns="_r").sort_values("onset_key")


# =========================================================== A. event type
cands = {"historical": TypeModel("historical", COLS), "logistic_C0.01": TypeModel("logistic", COLS, 0.01),
         "logistic_C0.1": TypeModel("logistic", COLS, 0.1), "hgb": TypeModel("hgb", COLS)}
for k, m in cands.items():
    m.fit(tr); log("type fit", k)
val_ll = {}
for k, m in cands.items():
    P = m.predict_proba(va)
    val_ll[k] = {tier: ie.multiclass(va.event_type[va.tier == tier].to_numpy(), P[va.tier == tier], va.w[va.tier == tier])["log_loss"] for tier in APPLICABLE}
    val_ll[k]["all"] = ie.multiclass(va.event_type.to_numpy(), P, va.w)["log_loss"]
best_type = min(val_ll, key=lambda k: val_ll[k]["all"])
R["type"] = dict(val_log_loss=val_ll, selected=best_type)
log("type selected", best_type, val_ll[best_type])
TM = cands[best_type]
for sp in EVAL:
    rows = D[sp][0]
    res = {}
    for k in ("historical", best_type) if best_type != "historical" else ("historical",):
        P = cands[k].predict_proba(rows)
        res[k] = ie.multiclass(rows.event_type.to_numpy(), P, rows.w)
        res[k]["by_tier"] = {tier: ie.multiclass(rows.event_type[rows.tier == tier].to_numpy(), P[rows.tier == tier], rows.w[rows.tier == tier])
                             for tier in APPLICABLE}
        if sp == "test":
            res[k]["reliability_ovr"] = ie.ovr_reliability(rows.event_type.to_numpy(), P, rows.w.to_numpy())
    if best_type != "historical":
        Ph, Pm = cands["historical"].predict_proba(rows), TM.predict_proba(rows)
        y = rows.event_type.to_numpy(); w = rows.w.to_numpy()

        def fn(idx):
            a = ie.multiclass(y[idx], Pm.iloc[idx], w[idx]); b = ie.multiclass(y[idx], Ph.iloc[idx], w[idx])
            return dict(ll_model=a["log_loss"], ll_hist=b["log_loss"], ll_diff=a["log_loss"] - b["log_loss"], brier_diff=a["brier"] - b["brier"])
        res["bootstrap"] = ie.cluster_bootstrap_fn(rows.scenario_id.to_numpy(), fn, B=100 if sp == "test" else 60)
    R["type"][sp] = res
    log("type eval", sp, {k: round(v["log_loss"], 4) for k, v in res.items() if isinstance(v, dict) and "log_loss" in v})
save()

# =========================================================== B. severity / duration / capacity loss
IM = {}
for meth in ["historical", "mean", "quantile", "joint", "independent"]:
    m = ImpactModel(meth, COLS).fit(tr, resid_rows=va if meth in ("joint", "independent") else None)
    IM[meth] = m; log("impact fit", meth)
cov = crossfit_coverage(IM["joint"], va, n=200, seed=0)
spread = choose_spread(cov)
IM["joint"].spread = spread; IM["independent"].spread = spread
R["spread_calibration"] = dict(crossfit_coverage={str(k): v for k, v in cov.items()}, chosen_spread=spread)
log("spread", spread, cov[1.0])
NDRAW = 300


def impact_eval(rows, seed):
    one = one_per_onset(rows, seed)
    nd = one[one.event_type != "discontinuation"].reset_index(drop=True)
    y = {"severity": nd.severity.to_numpy(), "log_duration": nd.log_duration.to_numpy()}
    out, mats = {}, {}
    rng = np.random.default_rng(seed)
    for meth in ["historical", "mean", "independent", "joint"]:
        S = IM[meth].sample(nd, NDRAW, rng)
        Ms = S.severity.to_numpy().reshape(len(nd), NDRAW); Md = S.log_duration.to_numpy().reshape(len(nd), NDRAW)
        mats[meth] = (Ms, Md)
        med_s, med_d = np.median(Ms, 1), np.median(Md, 1)
        o = dict(severity=dict(MAE=float(np.mean(np.abs(med_s - y["severity"]))), RMSE=float(np.sqrt(np.mean((med_s - y["severity"]) ** 2))),
                               CRPS=ie.crps_samples(y["severity"], Ms), coverage=ie.coverage_matrix(y["severity"], Ms),
                               pinball=ie.pinball(y["severity"], ie.quantiles_from_matrix(Ms, QS))),
                 duration=dict(MAE_days=float(np.mean(np.abs(np.exp(med_d) - np.exp(y["log_duration"])))),
                               MedAE_days=float(np.median(np.abs(np.exp(med_d) - np.exp(y["log_duration"])))),
                               CRPS_log=ie.crps_samples(y["log_duration"], Md), coverage=ie.coverage_matrix(y["log_duration"], Md),
                               pinball_log=ie.pinball(y["log_duration"], ie.quantiles_from_matrix(Md, QS)),
                               exceed_brier={str(d): float(np.mean(((np.exp(Md) > d).mean(1) - (np.exp(y["log_duration"]) > d)) ** 2)) for d in (30, 90, 180)}))
        cat_true = sev_cat(y["severity"])
        Pc = np.stack([(np.searchsorted(SEV_BINS, Ms, side="right") == j).mean(1) for j in range(4)], 1)
        o["severity_category"] = dict(brier=float(np.mean(((Pc - (cat_true[:, None] == np.array(SEV_CATS))) ** 2).sum(1))),
                                      confusion=pd.crosstab(pd.Series(cat_true, name="true"), pd.Series(np.array(SEV_CATS)[Pc.argmax(1)], name="pred")).to_dict())
        o["by_type"] = {k: dict(n=int((nd.event_type == k).sum()), sev_MAE=float(np.mean(np.abs(med_s - y["severity"])[nd.event_type == k])),
                                sev_cov80=ie.coverage_matrix(y["severity"][nd.event_type == k], Ms[nd.event_type.to_numpy() == k])[0.8],
                                dur_MedAE=float(np.median(np.abs(np.exp(med_d) - np.exp(y["log_duration"]))[nd.event_type == k])),
                                dur_cov80=ie.coverage_matrix(y["log_duration"][nd.event_type == k], Md[nd.event_type.to_numpy() == k])[0.8])
                        for k in TYPES if (nd.event_type == k).sum() > 5}
        o["by_tier"] = {tier: dict(sev_MAE=float(np.mean(np.abs(med_s - y["severity"])[nd.tier == tier])),
                                   dur_MedAE=float(np.median(np.abs(np.exp(med_d) - np.exp(y["log_duration"]))[nd.tier == tier]))) for tier in APPLICABLE}
        o["bounds_ok"] = bool(((Ms >= 0) & (Ms <= 1)).all() and np.isfinite(Md).all())
        out[meth] = o
    # quantile regression (direct quantiles)
    qs = IM["quantile"].quantiles(nd, "severity"); qd = IM["quantile"].quantiles(nd, "log_duration")
    out["quantile"] = dict(severity=dict(pinball=ie.pinball(y["severity"], qs), MAE=float(np.mean(np.abs(qs[0.5] - y["severity"]))),
                                         coverage_80=float(np.mean((y["severity"] >= qs[0.1]) & (y["severity"] <= qs[0.9])))),
                           duration=dict(pinball_log=ie.pinball(y["log_duration"], qd),
                                         MedAE_days=float(np.median(np.abs(np.exp(qd[0.5]) - np.exp(y["log_duration"])))),
                                         coverage_80=float(np.mean((y["log_duration"] >= qd[0.1]) & (y["log_duration"] <= qd[0.9])))))
    # dependence check: Spearman(severity, log duration) and joint exceedance, truth vs draws, by type
    dep = {}
    for k in TYPES:
        mk = (nd.event_type == k).to_numpy()
        if mk.sum() < 20:
            continue
        rho_true = spearmanr(y["severity"][mk], y["log_duration"][mk])[0]
        dep[k] = dict(truth=float(rho_true))
        for meth in ("joint", "independent", "historical"):
            Ms, Md = mats[meth]
            dep[k][meth] = float(spearmanr(Ms[mk, 0], Md[mk, 0])[0])
            dep[k][f"{meth}_joint_exceed"] = float(np.mean((Ms[mk] > np.quantile(y["severity"][mk], 0.75)) & (Md[mk] > np.quantile(y["log_duration"][mk], 0.75))))
        dep[k]["truth_joint_exceed"] = float(np.mean((y["severity"][mk] > np.quantile(y["severity"][mk], 0.75)) & (y["log_duration"][mk] > np.quantile(y["log_duration"][mk], 0.75))))
    out["dependence"] = dep
    # paired cluster bootstrap: joint vs historical CRPS (severity, log duration)
    g = nd.scenario_id.to_numpy()
    cj = {n: np.array([ie.crps_samples(y[n][i:i + 1], mats["joint"][j][i:i + 1]) for i in range(len(nd))]) for j, n in enumerate(["severity", "log_duration"])}
    ch = {n: np.array([ie.crps_samples(y[n][i:i + 1], mats["historical"][j][i:i + 1]) for i in range(len(nd))]) for j, n in enumerate(["severity", "log_duration"])}
    out["bootstrap_joint_minus_historical_CRPS"] = ie.cluster_bootstrap_fn(g, lambda idx: {n: float(cj[n][idx].mean() - ch[n][idx].mean()) for n in cj}, B=200)
    return out, nd, mats


R["impact"] = {}
for sp in ["val"] + EVAL:
    R["impact"][sp], nd, mats = impact_eval(D[sp][0], seed=1)
    if sp == "test":
        np.savez_compressed(f"{OUT}/impact_test_draws.npz", **{f"{m}_{q}": v[j] for m, v in mats.items() for j, q in enumerate(["sev", "ldur"])},
                            y_sev=nd.severity.to_numpy(), y_ldur=nd.log_duration.to_numpy(), types=nd.event_type.to_numpy())
    log("impact eval", sp, {m: (round(v["severity"]["CRPS"], 4), round(v["duration"]["CRPS_log"], 4), round(v["severity"]["coverage"][0.8], 3),
                                round(v["duration"]["coverage"][0.8], 3)) for m, v in R["impact"][sp].items() if m in ("historical", "joint", "independent", "mean")})
save()

# =========================================================== C. shared-root correlation rho_k (train)
on = D["train"][1]
nv = pd.read_parquet("data_v2/train/nodes_v2.parquet")
on = on.merge(nv[["scenario_id", "node_id", "region", "corridor", "parent_id"]], on=["scenario_id", "node_id"])
rho = {k: 0.0 for k in TYPES}
dis = on[on.event_type == "natural_disaster"]; rho["natural_disaster"] = float(dis.shared_root.mean())
for k, gcol, win in (("logistics_disruption", "corridor", 7), ("discontinuation", "parent_id", 30)):
    d = on[on.event_type == k]
    shared = []
    for (sid, g), x in d.groupby(["scenario_id", gcol]):
        days = x.onset_day.to_numpy(); nodes = x.node_id.to_numpy()
        for i in range(len(x)):
            shared.append(bool(((np.abs(days - days[i]) <= win) & (nodes != nodes[i])).any()))
    rho[k] = float(np.mean(shared)) if shared else 0.0
R["rho"] = rho
log("rho", rho)

# =========================================================== D. select the impact sampler on VALIDATION CRPS, save the generator
def select_impact(val):
    c = {m: (val[m]["severity"]["CRPS"], val[m]["duration"]["CRPS_log"]) for m in ("historical", "independent", "joint")}
    best = {j: min(v[j] for v in c.values()) for j in (0, 1)}
    score = {m: 0.5 * (v[0] / best[0] + v[1] / best[1]) for m, v in c.items()}
    return min(score, key=score.get), score


SEL_IMPACT, scores = select_impact(R["impact"]["val"])
R["impact_selection"] = dict(rule="lowest mean relative validation CRPS (severity, log-duration) among sampling methods", scores=scores, selected=SEL_IMPACT)
log("impact sampler selected", SEL_IMPACT, scores)
base = {H: joblib.load(f"results/v2/models/H{H}_base_rate.joblib").rate_ for H in (7, 14, 30, 60)}
gen = ScenarioGenerator(TM, IM[SEL_IMPACT], rho, base, COLS, dict(type_model=best_type, impact_model=f"{SEL_IMPACT}(spread={spread})",
                                                                 phase3="results/v2/models/selected", seed=0))
gen.save(f"{OUT}/generator")
for meth in ("historical", "mean", "independent", "joint"):
    joblib.dump(IM[meth], f"{OUT}/impact_{meth}.joblib", compress=3)
joblib.dump(cands["historical"], f"{OUT}/type_historical.joblib", compress=3)
save()

# =========================================================== E. event-level downstream impact through the simulator
N_EV, N_DR = 200, 15


def _downstream(args):
    sid, split_idx, node, etype, onset, true_row, draws = args
    twin = network_twin("test", split_idx)
    t = max(onset - 30, 0)
    base = run(twin, [])
    ev = dict(true_row, node_id=node, event_type=etype, onset_day=onset)
    if etype == "discontinuation":
        ev["link_id"] = true_row["link_id"]
    y = impact_metrics(run(twin, to_sim_events([ev], twin)), base, twin, t)
    preds = {}
    for meth, rows in draws.items():
        cache = {}
        vals = []
        for r in rows:
            key = (round(r["severity"], 4), r.get("duration"))
            if key not in cache:
                cache[key] = impact_metrics(run(twin, to_sim_events([dict(r, node_id=node, event_type=etype, onset_day=onset,
                                                                         link_id=true_row.get("link_id"))], twin)), base, twin, t)
            vals.append(cache[key])
        preds[meth] = vals
    return sid, node, etype, y, preds


te_on = D["test"][1]
rng = np.random.default_rng(7)
pick = te_on[te_on.onset_day >= 40].sample(N_EV, random_state=7)
rows_te = one_per_onset(D["test"][0], seed=3).set_index("onset_key")
jobs = []
for o in pick.itertuples():
    if o.onset_key not in rows_te.index:
        continue
    x = rows_te.loc[[o.onset_key]].copy()
    true = dict(severity=o.severity, duration=o.duration, permanent=o.permanent, theta_down=o.theta_down, theta_up=o.theta_up,
                reject_rate=o.reject_rate, leadtime_mult=o.leadtime_mult)
    if o.event_type == "discontinuation":
        true["link_id"] = int(json.loads(o.affected_links)[0]) if json.loads(o.affected_links) else 0
    draws = {}
    for meth in ("historical", "mean", "independent", "joint"):
        S = IM[meth].sample(x, N_DR, rng)
        draws[meth] = S.drop(columns=["row", "draw"]).to_dict("records")
    jobs.append((o.scenario_id, int(o.scenario_id.split("-")[1]), o.node_id, o.event_type, int(o.onset_day), true, draws))
with Pool(2) as pool:
    res = pool.map(_downstream, jobs, chunksize=4)
METRICS = ["unmet_frac", "unmet_frac_critical", "shortage_product_days", "products_short", "sites_impaired", "lines_impaired",
           "max_inventory_depletion", "delivery_shortfall"]
dsum = {}
for meth in ("historical", "mean", "independent", "joint"):
    dsum[meth] = {}
    for mt in METRICS:
        yv = np.array([r[3][mt] for r in res], float); Mv = np.array([[p[mt] for p in r[4][meth]] for r in res], float)
        dsum[meth][mt] = dict(MAE_median=float(np.mean(np.abs(np.median(Mv, 1) - yv))), CRPS=ie.crps_samples(yv, Mv),
                              coverage=ie.coverage_matrix(yv, Mv), mean_pred=float(Mv.mean()), mean_true=float(yv.mean()))
R["downstream_event_level"] = dict(n_events=len(res), draws=N_DR, by_method=dsum,
                                   by_type={k: dict(n=sum(1 for r in res if r[2] == k),
                                                    true_mean={mt: float(np.mean([r[3][mt] for r in res if r[2] == k])) for mt in METRICS})
                                            for k in TYPES})
pd.DataFrame([dict(scenario_id=r[0], node_id=r[1], event_type=r[2], **{f"true_{m}": r[3][m] for m in METRICS},
                   **{f"joint_med_{m}": float(np.median([p[m] for p in r[4]["joint"]])) for m in METRICS},
                   **{f"joint_q10_{m}": float(np.quantile([p[m] for p in r[4]["joint"]], 0.1)) for m in METRICS},
                   **{f"joint_q90_{m}": float(np.quantile([p[m] for p in r[4]["joint"]], 0.9)) for m in METRICS}) for r in res]).to_parquet(f"{OUT}/downstream_event_level.parquet")
log("downstream", {m: round(dsum["joint"][m]["coverage"][0.8], 3) for m in METRICS})
save()
log("done")
