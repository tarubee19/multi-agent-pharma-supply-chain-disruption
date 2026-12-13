"""Task 4: why do pooled AUROCs for API-shortage onsets fall below 0.5? Uses VAL (and train for static facts) only; no holdout, no test.
Checks: (1) tier-matched AUROC (artefact test), (2) label/onset attribution, (3) base rates by tier/type, (4) signal availability for API nodes,
(5) single-feature lifts on API nodes, (6) oracle on hidden hazard (analysis only), (7) timing/duration of API onsets.
    python research/pharma_mas_forecasting/experiments/ablations/api_shortage_investigation.py"""
import os, sys, json, glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from mapsc.forecast.labels import build_node_labels
CACHE = A.CACHE.replace("tables", ""); R = {}
va = A.table("val"); cols = A.feature_cols(va); P = joblib.load(os.path.join(CACHE, "e1_preds.joblib"))
lab = build_node_labels(A.DATA_ROOT, "val"); on = lab["onsets"]
typ = {(s, n, d): t for s, n, d, t in zip(on.scenario_id, on.node_id, on.onset_day, on.event_type)}
va["otype"] = [typ.get((s, n, t + dd)) if dd > 0 else None for s, n, t, dd in zip(va.scenario_id, va.node_id, va.t, va.days_to_onset)]
va["api"] = (va.tier == "api_supplier")
# (2)(3) onset counts and per-node-week base rates by tier and type
ct = on.merge(pd.read_parquet(f"{A.DATA_ROOT}/val/nodes_v2.parquet")[["scenario_id", "node_id", "tier"]], on=["scenario_id", "node_id"])
R["onsets_by_tier_type"] = ct.groupby(["tier", "event_type"]).size().unstack(fill_value=0).to_dict()
nodes = va.groupby("tier").node_id.size().to_dict(); R["rows_by_tier"] = nodes
for H in A.HORIZONS:
    y = va[f"y{H}"]; m = y >= 0
    R[f"base_rate_H{H}"] = {t: float((y[m & (va.tier == t)] == 1).mean()) for t in ("manufacturer", "api_supplier")}
# (1) pooled vs tier-matched AUROC for each onset type, using saved val predictions of the centralised LightGBM
rows = []
for H in A.HORIZONS:
    p = P[("lgbm", H, "val")]; y = va[f"y{H}"].to_numpy(); mk = (y >= 0) & ~np.isnan(p)
    for ty in sorted(set(va.otype.dropna())):
        pos = mk & (va.otype == ty).to_numpy() & (y == 1); neg = mk & (y == 0)
        if pos.sum() < 30: continue
        pooled = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[p[pos], p[neg]])
        tier_of_pos = va.tier[pos].mode()[0]; negm = neg & (va.tier == tier_of_pos).to_numpy()
        matched = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(negm.sum())], np.r_[p[pos], p[negm]])
        rows.append(dict(H=H, type=ty, n_pos=int(pos.sum()), pos_tier=tier_of_pos, pooled_auroc=pooled, tier_matched_auroc=matched))
T1 = pd.DataFrame(rows); T1.to_csv(A.PKG + "/results/ablations/api_tier_matched_auroc.csv", index=False); print(T1.round(3).to_string(index=False))
# (4) signal availability for API-tier rows vs manufacturer rows
nev = [c for c in cols if c.endswith("__never")]
avail = va.groupby("tier")[nev].mean().T; avail.to_csv(A.PKG + "/results/ablations/api_signal_never_observed.csv"); print("share of API/manufacturer rows with the signal observed by day t:"); print((1 - avail).round(2).to_string())
# (5) single-feature AUROC on API-tier rows: API-shortage positives vs other API-tier negatives (H=30)
H = 30; y = va[f"y{H}"].to_numpy(); mk = (y >= 0) & va.api.to_numpy()
pos = mk & (va.otype == "api_shortage").to_numpy() & (y == 1); neg = mk & (y == 0)
fa = []
for c in [c for c in cols if c not in ("tier", "region")]:
    v = va[c].to_numpy(float); a, b = v[pos], v[neg]
    if np.isfinite(a).sum() < 20 or np.isfinite(b).sum() < 20 or np.nanstd(np.r_[a, b]) == 0: continue
    fill = np.nanmedian(b); xs = np.r_[np.nan_to_num(a, nan=fill), np.nan_to_num(b, nan=fill)]
    au = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], xs); fa.append(dict(feature=c, auroc=au, strength=abs(au - .5)))
FA = pd.DataFrame(fa).sort_values("strength", ascending=False); FA.head(15).to_csv(A.PKG + "/results/ablations/api_top_features.csv", index=False); print(FA.head(10).round(3).to_string(index=False))
# same for quality_failure on manufacturer rows (comparison)
mkm = (y >= 0) & ~va.api.to_numpy(); posm = mkm & (va.otype == "quality_failure").to_numpy() & (y == 1); negm = mkm & (y == 0)
fm = []
for c in [c for c in cols if c not in ("tier", "region")]:
    v = va[c].to_numpy(float); a, b = v[posm], v[negm]
    if np.isfinite(a).sum() < 20 or np.nanstd(np.r_[a, b]) == 0: continue
    fill = np.nanmedian(b); au = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[np.nan_to_num(a, nan=fill), np.nan_to_num(b, nan=fill)]); fm.append(abs(au - .5))
R["best_single_feature_strength_api_shortage_on_api_nodes"] = float(FA.strength.max()); R["best_single_feature_strength_quality_failure_on_mfr_nodes"] = float(max(fm))
# (6) oracle on hidden hazard (analysis only): true_hazard at t (prediction day) vs same targets
nh = pd.concat([pd.read_parquet(f, columns=["scenario_id", "node_id", "day", "true_hazard"]) for f in sorted(glob.glob(f"{A.DATA_ROOT}/val/node_health/*.parquet"))])
m = va[["scenario_id", "node_id", "t"]].merge(nh.rename(columns={"day": "t"}), on=["scenario_id", "node_id", "t"], how="left"); va["oracle"] = m.true_hazard.to_numpy()
orow = []
for H in A.HORIZONS:
    y = va[f"y{H}"].to_numpy(); mk = (y >= 0) & va.oracle.notna().to_numpy()
    for tier, label in (("api_supplier", "API nodes: all onsets"), ("manufacturer", "manufacturer nodes: all onsets")):
        mt = mk & (va.tier == tier).to_numpy(); orow.append(dict(H=H, group=label, oracle_auroc=roc_auc_score(y[mt], va.oracle[mt]),
                    model_auroc=roc_auc_score(y[mt], P[("lgbm", H, "val")][mt]) if not np.isnan(P[("lgbm", H, "val")][mt]).any() else float("nan")))
    mt = mk & va.api.to_numpy() & (((va.otype == "api_shortage") & (y == 1)) | (y == 0)).to_numpy()
    orow.append(dict(H=H, group="API nodes: api_shortage only", oracle_auroc=roc_auc_score(y[mt], va.oracle[mt]), model_auroc=roc_auc_score(y[mt], P[("lgbm", H, "val")][mt])))
OR = pd.DataFrame(orow); OR.to_csv(A.PKG + "/results/ablations/api_oracle.csv", index=False); print(OR.round(3).to_string(index=False))
# (7) timing/duration
e = pd.read_parquet(f"{A.DATA_ROOT}/val/events.parquet"); ap = e[e.event_type == "api_shortage"]; q = e[e.event_type == "quality_failure"]
R["api_event_duration_median_days"] = float((ap.end_day - ap.start_day).median()); R["quality_event_duration_median_days"] = float((q.end_day - q.start_day).median())
R["api_events"] = int(len(ap)); R["api_pathways"] = ap.v2_pathway.value_counts().to_dict()
R["api_onset_share_in_label_set"] = float((on.event_type == "api_shortage").mean())
json.dump(R, open(A.PKG + "/results/ablations/api_investigation.json", "w"), indent=1, default=str); print(json.dumps(R, indent=1, default=str)[:1800])
