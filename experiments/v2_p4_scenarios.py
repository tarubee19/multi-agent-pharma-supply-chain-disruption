"""
Phase 4 (part 2): horizon consistency, network-day scenario quality vs realised held-out outcomes, baselines,
ablations, probability-scaling sensitivity and OOD.

    python experiments/v2_p4_scenarios.py      -> results/v2/phase4/scenario_metrics.json (+ per-net-day parquet)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mapsc.forecast import evaluate as ev3  # noqa: E402
from mapsc.forecast import impact_evaluate as ie  # noqa: E402
from mapsc.forecast.dataset import load_tables  # noqa: E402
from mapsc.forecast.labels import build_node_labels  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402
from mapsc.forecast.scenario_adapter import impact_metrics, network_twin, run  # noqa: E402
from mapsc.forecast.scenarios import TYPES, ScenarioGenerator  # noqa: E402

OUT = "results/v2/phase4"
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
M = {}
save = lambda: json.dump(M, open(f"{OUT}/scenario_metrics.json", "w"), indent=1, default=float)
QTY = ["n_events", "unmet_frac", "unmet_frac_critical", "shortage_product_days", "products_short", "sites_impaired",
       "max_inventory_depletion", "delivery_shortfall"]
SEVERE = lambda d: (d["unmet_frac_critical"] >= 0.01) | (d["shortage_product_days"] >= 30)   # fixed a priori

# ================================================================= 1. horizon consistency (Phase 3 test predictions)
def horizon_consistency():
    P = pd.read_parquet("results/v2/phase3_predictions/test.parquet")
    m3 = json.load(open("results/v2/phase3_metrics.json"))
    sel = {H: m3["eval"]["test"][f"H{H}"]["selected"] for H in (7, 14, 30, 60)}
    W = pd.concat([P[(P.horizon == H) & (P.model == sel[H])].set_index(["scenario_id", "node_id", "t"])[["p_raw", "p_cal", "y"]]
                   .rename(columns=lambda c: f"{c}_{H}") for H in (7, 14, 30, 60)], axis=1)
    cal = W[[f"p_cal_{H}" for H in (7, 14, 30, 60)]].to_numpy()
    mono = np.maximum.accumulate(cal, axis=1)
    hc = {"violations_any": float((np.diff(cal, axis=1) < -1e-12).any(1).mean()), "rows": int(len(W))}
    for j, H in enumerate((7, 14, 30, 60)):
        y = W[f"y_{H}"].to_numpy(); m = y >= 0
        hc[f"H{H}"] = {name: {k: v for k, v in ev3.full(y[m], p[m]).items() if k in ("auroc", "auprc", "brier", "log_loss", "ece_q15", "cal_slope", "cal_intercept")}
                       for name, p in (("raw", W[f"p_raw_{H}"].to_numpy()), ("calibrated", cal[:, j]), ("monotone", mono[:, j]))}
        hc[f"H{H}"]["changed_by_monotone"] = float((mono[:, j] > cal[:, j] + 1e-12).mean())
        hc[f"H{H}"]["mean_abs_change_when_changed"] = float(np.mean((mono[:, j] - cal[:, j])[mono[:, j] > cal[:, j] + 1e-12])) if (mono[:, j] > cal[:, j]).any() else 0.0
    M["horizon_consistency"] = hc
    log("horizon consistency", hc["violations_any"])

    return hc


# ================================================================= worker
_G = {}


def _init():
    _G["gen"] = ScenarioGenerator.load(f"{OUT}/generator")
    _G["fc"] = RiskForecaster.load("results/v2/models/selected")
    _G["imp"] = {k: joblib.load(f"{OUT}/impact_{k}.joblib") for k in ("historical", "mean", "independent", "joint")}
    cfg = json.load(open("results/v2/models/config.json"))
    lr = {H: joblib.load(f"results/v2/models/H{H}/{cfg['configs'][str(H)]['logistic']}.joblib") for H in (7, 14, 30, 60)}
    sel_ = {H: joblib.load(f"results/v2/models/H{H}_selection.joblib") for H in (7, 14, 30, 60)}
    _G["fc_lr"] = RiskForecaster(lr, {H: sel_[H]["cals"]["logistic"] for H in lr}, _G["fc"].cols, _G["fc"].bins, "phase3-logistic-all-horizons",
                                 {H: _G["fc"].thresholds[H] for H in lr})


def _split_data(split):
    if split not in _G:
        tb = load_tables("data_v2", split); lab = build_node_labels("data_v2", split)
        _G[split] = dict(tables=tb, lab=lab, pi=ie.PerfectInformation("data_v2", split))
    return _G[split]


VARIANTS = {
    "selected": {}, "D_conditional_joint_impact": dict(impact="joint"), "B_mean_impact": dict(impact="mean"),
    "C_independent_impact": dict(impact="independent"), "G_historical_risk": dict(probability_mode="historical"),
    "no_type_model": dict(use_type_model=False), "no_correlation": dict(correlation=False), "no_dependency_graph": dict(use_graph=False),
    "no_uncertainty": dict(point_impact=True), "scale_0.7": dict(probability_mode="scale_0.7"), "scale_1.5": dict(probability_mode="scale_1.5"),
    "severe_regime": dict(probability_mode="severe"), "noisy_regime": dict(probability_mode="noisy"),
    "api_historical": dict(api_mode="historical"), "api_shrink": dict(api_mode="shrink"), "phase3_logistic": dict(fc="lr"),
    "oracle_occurrence": dict(oracle=True),
}


def _job(args):
    try:
        return _job_inner(args)
    except Exception as e:                                       # fail soft: one network-day must not kill the batch
        import traceback
        return dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-600:], split=args[0], i=args[1], t=args[2], variant=args[3])


def _job_inner(args):
    split, i, t, variant, n_draws = args
    if "gen" not in _G:
        _init()
    S = _split_data(split)
    sid = f"{split}-{i:05d}"
    tb = {k: v[v.scenario_id == sid] for k, v in S["tables"].items()}
    meta = S["lab"]["meta"]; g_idx = np.where(meta.scenario_id.to_numpy() == sid)[0]
    active = [meta.node_id.iloc[g] for g in g_idx if S["lab"]["ongoing"][g, t]]
    twin = network_twin(split, i)
    cfg = VARIANTS[variant]
    gen = _G["gen"]
    if cfg.get("oracle"):
        gen = ie.oracle_occurrence_generator(gen, S["lab"]["onsets"], sid, t)
    kw = dict(probability_mode=cfg.get("probability_mode", "nominal"), api_mode=cfg.get("api_mode", "learned"),
              correlation=cfg.get("correlation", True) and not cfg.get("oracle"), use_type_model=cfg.get("use_type_model", True),
              point_impact=cfg.get("point_impact", False), use_graph=cfg.get("use_graph", True), active_nodes=active,
              impact_model=_G["imp"][cfg["impact"]] if "impact" in cfg else None)
    fc = _G["fc_lr"] if cfg.get("fc") == "lr" else _G["fc"]
    res = gen.generate(tb, t, fc, twin=twin, n_scenarios=n_draws, seed=1000 * i + t, **kw)
    sc = res.scenarios
    counts = np.round(sc.weight.to_numpy() * n_draws).astype(int)                    # expand to the N equally weighted draws
    pred = {q: np.repeat(sc[q].to_numpy(float) if q != "n_events" else sc.n_events.to_numpy(float), counts) for q in QTY}
    evs = res.events
    w_ev = 1.0 / n_draws
    pred_types = evs.event_type.value_counts().reindex(TYPES, fill_value=0).to_numpy() * w_ev if len(evs) else np.zeros(len(TYPES))
    co = evs.groupby(["scenario_id", "region"]).size() if len(evs) else pd.Series(dtype=int)
    p_co = float(co[co >= 2].reset_index().scenario_id.nunique() / n_draws) if len(co) else 0.0
    # realised (hidden truth, evaluation only)
    on = S["lab"]["onsets"]; r_on = on[(on.scenario_id == sid) & (on.onset_day > t) & (on.onset_day <= t + 60) & ~on.node_id.isin(active)]
    r_on = r_on.sort_values("onset_day").drop_duplicates("node_id")
    nodes_reg = tb["nodes_v2"].set_index("node_id").region
    real = dict(n_events=float(len(r_on)))
    pe = S["pi"].events(sid, t)
    base = run(twin, [])
    real.update({k: v for k, v in impact_metrics(run(twin, pe), base, twin, t).items() if k in QTY} if pe else {q: 0.0 for q in QTY if q != "n_events"})
    real_types = r_on.event_type.value_counts().reindex(TYPES, fill_value=0).to_numpy()
    real_co = bool((r_on.node_id.map(nodes_reg).value_counts() >= 2).any()) if len(r_on) else False
    return dict(split=split, i=i, t=t, variant=variant, pred={q: v.astype(np.float32) for q, v in pred.items()}, real=real,
                pred_types=pred_types, real_types=real_types, p_co=p_co, real_co=real_co,
                pred_offsets=evs.onset_offset.to_numpy() if len(evs) else np.array([]), real_offsets=(r_on.onset_day - t).to_numpy(),
                no_dis_w=float(res.meta["no_disruption_weight"]), no_dis_analytic=float(res.meta["no_disruption_weight_independent_analytic"]),
                weight_sum=float(res.meta["weight_sum"]), n_nodes=len(res.node_risk), transform=res.meta["transform_report"],
                n_scen=len(sc), n_shared_roots=int(evs[evs.shared_root].root_id.nunique()) if len(evs) else 0,
                shared_hit_frac=float(evs[evs.shared_root].groupby("root_id").size().mean()) if len(evs) and evs.shared_root.any() else None)


def summarise(rs):
    out = {}
    for q in QTY:
        y = np.array([r["real"][q] for r in rs], float)
        Mx = np.stack([r["pred"][q] for r in rs]).astype(float)
        pits = ie.pit(y, Mx + np.random.default_rng(0).uniform(-1e-9, 1e-9, Mx.shape))
        mix = Mx.ravel()
        out[q] = dict(coverage=ie.coverage_matrix(y, Mx), CRPS=ie.crps_samples(y, Mx), CRPS_no_disruption=float(np.mean(np.abs(y))),
                      mean_pred=float(Mx.mean()), mean_real=float(y.mean()), expected_error=float(Mx.mean(1).mean() - y.mean()),
                      pit_hist=np.histogram(pits, bins=10, range=(0, 1))[0].tolist(),
                      pooled_quantiles={str(p): dict(pred=float(np.quantile(mix, p)), real=float(np.quantile(y, p))) for p in (0.5, 0.8, 0.9, 0.95, 0.99)},
                      cvar90=dict(pred=float(np.mean(np.sort(mix)[int(0.9 * len(mix)):])), real=float(np.mean(np.sort(y)[int(0.9 * len(y)):]))),
                      p_positive=dict(pred=float((Mx > 1e-9).mean()), real=float((y > 1e-9).mean())))
    # severe shortage probability
    ps = np.array([np.mean(SEVERE(r["pred"])) for r in rs]); ys = np.array([bool(SEVERE(pd.Series(r["real"]))) for r in rs], float)
    out["severe_shortage"] = dict(def_="unmet_frac_critical >= 1% or shortage_product_days >= 30", brier=float(np.mean((ps - ys) ** 2)),
                                  brier_climatology=float(np.mean((ys.mean() - ys) ** 2)), mean_p=float(ps.mean()), freq=float(ys.mean()))
    out["types"] = dict(pred_expected=dict(zip(TYPES, np.sum([r["pred_types"] for r in rs], 0).tolist())),
                        realised=dict(zip(TYPES, np.sum([r["real_types"] for r in rs], 0).tolist())))
    out["regional_cofailure"] = dict(pred=float(np.mean([r["p_co"] for r in rs])), real=float(np.mean([r["real_co"] for r in rs])))
    po = np.concatenate([r["pred_offsets"] for r in rs]); ro = np.concatenate([r["real_offsets"] for r in rs])
    bins = [0, 7, 14, 30, 60]
    out["onset_timing"] = dict(pred=np.histogram(po, bins)[0].tolist(), real=np.histogram(ro, bins)[0].tolist(),
                               pred_share=(np.histogram(po, bins)[0] / max(len(po), 1)).tolist(), real_share=(np.histogram(ro, bins)[0] / max(len(ro), 1)).tolist())
    out["weights"] = dict(sum_min=float(min(r["weight_sum"] for r in rs)), sum_max=float(max(r["weight_sum"] for r in rs)),
                          no_disruption_mean=float(np.mean([r["no_dis_w"] for r in rs])), no_disruption_analytic_mean=float(np.mean([r["no_dis_analytic"] for r in rs])),
                          no_disruption_min=float(min(r["no_dis_w"] for r in rs)))
    out["correlation"] = dict(shared_roots_per_netday=float(np.mean([r["n_shared_roots"] for r in rs])),
                              mean_nodes_per_shared_root=float(np.nanmean([r["shared_hit_frac"] for r in rs if r["shared_hit_frac"] is not None])) if any(r["shared_hit_frac"] for r in rs) else None)
    out["n_netdays"] = len(rs)
    return out


def boot_crps(rs_a, rs_b, q, B=200):
    """Paired network-cluster bootstrap of CRPS(a) - CRPS(b) on identical net-days."""
    ya = np.array([r["real"][q] for r in rs_a]); A = np.stack([r["pred"][q] for r in rs_a]).astype(float); Bm = np.stack([r["pred"][q] for r in rs_b]).astype(float)
    ca = np.array([ie.crps_samples(ya[k:k + 1], A[k:k + 1]) for k in range(len(ya))]); cb = np.array([ie.crps_samples(ya[k:k + 1], Bm[k:k + 1]) for k in range(len(ya))])
    g = np.array([r["i"] for r in rs_a])
    return ie.cluster_bootstrap_fn(g, lambda idx: {"diff": float(ca[idx].mean() - cb[idx].mean())}, B=B)["diff"] | dict(mean=float(ca.mean() - cb.mean()))


def summarise_all(raw):
    """Rebuild every scenario metric from the raw per-network-day results (no simulation)."""
    res_main = [r for r in raw["main"] if "error" not in r]
    M["main_test"] = summarise(res_main)
    M["main_test"]["vs_no_disruption"] = {q: dict(CRPS_model=M["main_test"][q]["CRPS"], CRPS_no_disruption=M["main_test"][q]["CRPS_no_disruption"]) for q in QTY}
    res_abl = [r for r in raw["abl"] if "error" not in r]
    ok = None
    for v in VARIANTS:
        ids = {(r["i"], r["t"]) for r in res_abl if r["variant"] == v}
        ok = ids if ok is None else ok & ids
    res_abl = [r for r in res_abl if (r["i"], r["t"]) in ok]
    byv = {v: sorted([r for r in res_abl if r["variant"] == v], key=lambda r: (r["i"], r["t"])) for v in VARIANTS}
    M["ablations_test_subset"] = {v: summarise(rs) for v, rs in byv.items()}
    M["ablations_paired_vs_D"] = {v: {q: boot_crps(rs, byv["selected"], q) for q in ("n_events", "unmet_frac", "shortage_product_days", "products_short")}
                                  for v, rs in byv.items() if v != "selected"}
    res_ood = [r for r in raw["ood"] if "error" not in r]
    M["ood"] = {f"{sp}|{v}": summarise([r for r in res_ood if r["split"] == sp and r["variant"] == v])
                for sp, v in sorted({(r["split"], r["variant"]) for r in res_ood})}
    M["failures"] = {k: [r for r in raw[k] if "error" in r] for k in ("main", "abl", "ood")}
    return res_main, res_abl, res_ood


if __name__ == "__main__" and "--from-raw" in sys.argv:
    M["horizon_consistency"] = horizon_consistency()
    rm, ra, ro = summarise_all(joblib.load(f"{OUT}/scenario_raw.joblib"))
    M["rebuilt_from_raw"] = True
    save(); log("metrics rebuilt from raw", len(rm), len(ra), len(ro))
elif __name__ == "__main__":
    M["horizon_consistency"] = horizon_consistency(); save()
    DAYS = (180, 450)
    main = [("test", i, t, "selected", 200) for i in range(100) for t in DAYS]
    sub_ids = list(range(30))
    abl = [("test", i, t, v, 150) for v in VARIANTS for i in sub_ids for t in DAYS]
    ood = [(sp, i, t, "selected", 200) for sp in ("test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal") for i in range(20) for t in DAYS]
    ood += [(sp, i, t, v, 200) for sp in ("test_ood_severe", "test_ood_noise") for v in ("severe_regime", "noisy_regime") for i in range(20) for t in DAYS]
    with Pool(2, initializer=_init) as pool:
        cache_main = f"{OUT}/scenario_main_raw.joblib"
        res_main = joblib.load(cache_main) if os.path.exists(cache_main) else pool.map(_job, main, chunksize=5)
        joblib.dump(res_main, cache_main, compress=3)
        M["failures"] = {"main": [r for r in res_main if "error" in r]}
        res_main = [r for r in res_main if "error" not in r]; log("main done", len(res_main))
        M["main_test"] = summarise(res_main)
        M["main_test"]["vs_no_disruption"] = {q: dict(CRPS_model=M["main_test"][q]["CRPS"], CRPS_no_disruption=M["main_test"][q]["CRPS_no_disruption"]) for q in QTY}
        save()
        res_abl = pool.map(_job, abl, chunksize=5)
        M["failures"]["ablations"] = [r for r in res_abl if "error" in r]
        res_abl = [r for r in res_abl if "error" not in r]; log("ablations done", len(res_abl), "failures", len(M["failures"]["ablations"]))
        ok = {(r["i"], r["t"]) for r in res_abl if r["variant"] == "selected"}
        for v in VARIANTS:                                         # keep only net-days present for every variant (paired comparison)
            ok &= {(r["i"], r["t"]) for r in res_abl if r["variant"] == v}
        res_abl = [r for r in res_abl if (r["i"], r["t"]) in ok]
        byv = {v: [r for r in res_abl if r["variant"] == v] for v in VARIANTS}
        M["ablations_test_subset"] = {v: summarise(rs) for v, rs in byv.items()}
        M["ablations_paired_vs_D"] = {v: {q: boot_crps(rs, byv["selected"], q) for q in ("n_events", "unmet_frac", "shortage_product_days", "products_short")}
                                      for v, rs in byv.items() if v != "selected"}
        save()
        res_ood = pool.map(_job, ood, chunksize=5)
        M["failures"]["ood"] = [r for r in res_ood if "error" in r]
        res_ood = [r for r in res_ood if "error" not in r]; log("ood done", len(res_ood))
        M["ood"] = {f"{sp}|{v}": summarise([r for r in res_ood if r["split"] == sp and r["variant"] == v])
                    for sp, v in sorted({(r["split"], r["variant"]) for r in res_ood})}
        save()
    flat = [dict(split=r["split"], i=r["i"], t=r["t"], variant=r["variant"], **{f"real_{q}": r["real"][q] for q in QTY},
                 **{f"pred_mean_{q}": float(np.mean(r["pred"][q])) for q in QTY}, **{f"pred_q90_{q}": float(np.quantile(r["pred"][q], 0.9)) for q in QTY},
                 no_dis_w=r["no_dis_w"], p_co=r["p_co"], real_co=r["real_co"]) for r in res_main + res_abl + res_ood]
    pd.DataFrame(flat).to_parquet(f"{OUT}/scenario_netdays.parquet")
    joblib.dump(dict(main=res_main, abl=res_abl, ood=res_ood), f"{OUT}/scenario_raw.joblib", compress=3)
    log("done")
