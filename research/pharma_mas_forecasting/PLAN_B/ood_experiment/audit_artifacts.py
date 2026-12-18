"""Phase-1 audit: verifies every frozen checkpoint loads and matches its intended identity; checks the OOD split and schema; writes results/audit.json.
  python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/audit_artifacts.py"""
import os, sys, json, hashlib, glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))); os.environ["GEN"] = "g2"
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = A.CACHE.replace("tables", ""); PB = os.path.join(A.PKG, "PLAN_B"); SEEDS = [2, 3, 4, 5]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
res = {"seeds": {}, "split": {}, "schema": {}}
sel = json.load(open(os.path.join(PB, "results", "pilot", "selection.json"))); frozen = {"fixed": {s: sel["S-fixed"][s]["selected"] for s in sel["S-fixed"]}, "random": {s: sel["S-random"][s]["selected"] for s in sel["S-random"]}}; res["frozen_selection"] = frozen
for sd in SEEDS:
    r = {}; paths = {"arch_bundle": f"g2_arch_bundle_seed{sd}.joblib", "e_aug": f"g2_e_aug_seed{sd}.joblib", "cands": f"planb_g2_cands_seed{sd}.joblib", "central_s": f"planb_g2_central_s_seed{sd}.joblib", "confirm_teams": f"planb_g2_confirm_teams_seed{sd}.joblib"}
    for k, f in paths.items():
        p = os.path.join(CACHE, f); r[k] = dict(path=os.path.relpath(p, A.PKG), exists=os.path.exists(p), sha256_16=sha(p) if os.path.exists(p) else None, size_mb=round(os.path.getsize(p) / 1e6, 1) if os.path.exists(p) else None)
    try:
        b = joblib.load(os.path.join(CACHE, paths["arch_bundle"])); r["arch_bundle"]["keys"] = sorted(map(str, b.keys())); r["arch_bundle"]["specialists"] = sorted(b["sysm"].agents.keys()); r["arch_bundle"]["has_aug_model_H"] = sorted(map(str, b["aug_model"].keys())); r["arch_bundle"]["budgets"] = {int(H): b["choice"][H]["budget"] for H in (7, 14, 30, 60)}
        e = joblib.load(os.path.join(CACHE, paths["e_aug"])); r["e_aug"]["keys"] = sorted(map(str, e.keys()))
        c = joblib.load(os.path.join(CACHE, paths["cands"])); ids = {(s, k) for (s, k) in c}; need = {(s, frozen["fixed"][s]) for s in frozen["fixed"] if frozen["fixed"][s] != "clean"} | {(s, frozen["random"][s]) for s in frozen["random"] if frozen["random"][s] != "clean"}
        r["cands"]["n_candidates"] = len(c); r["cands"]["frozen_selected_present"] = bool(need <= ids); r["cands"]["missing_selected"] = sorted(map(str, need - ids))
        cs = joblib.load(os.path.join(CACHE, paths["central_s"])); r["central_s"]["keys"] = sorted(map(str, cs.keys())); r["central_s"]["n_a_models"] = len(cs["a_models"])
        tm = joblib.load(os.path.join(CACHE, paths["confirm_teams"])); r["confirm_teams"]["teams"] = sorted(tm.keys()); r["confirm_teams"]["horizon_meta"] = sorted(map(int, tm["random_individual"][0].keys()))
        r["loads"] = True; r["ok"] = all(r[k]["exists"] for k in paths) and r["cands"]["frozen_selected_present"] and {"clean", "fixed_individual", "random_individual"} <= set(tm)
    except Exception as ex: r["loads"] = False; r["ok"] = False; r["error"] = repr(ex)
    res["seeds"][str(sd)] = r
X = pd.read_parquet(os.path.join(HERE, "data", "planb_ood.parquet")); cols = A.feature_cols(X); groups, _ = A.specialist_columns(cols)
res["schema"] = {"n_feature_cols": len(cols), "specialists": {s: len(c) for s, c in groups.items()}, "dynamic_units": len(T.dynamic_units(cols)), "ood_groups": {g: [c for u in us for c in T.feature_units(cols)[u]].__len__() for g, us in T.all_groups(cols).items()},
                  "group_cover_exact": sorted(u for us in T.all_groups(cols).values() for u in us) == sorted(T.dynamic_units(cols)), "groups_disjoint": len([u for us in T.all_groups(cols).values() for u in us]) == len(set(u for us in T.all_groups(cols).values() for u in us))}
ref = A.table("planb_confirm"); res["split"] = {"ood_rows": len(X), "ood_networks": int(X.scenario_id.nunique()), "ood_ids_example": X.scenario_id.iloc[0], "same_columns_as_confirm": list(X.columns) == list(ref.columns),
    "id_overlap_with": {sp: int(len(set(X.scenario_id) & set(pd.read_parquet(os.path.join(A.G2DIR, f"{sp}.parquet"), columns=['scenario_id']).scenario_id))) for sp in ("train", "val", "test", "confirm", "confirm2", "planb_pilot", "planb_confirm")},
    "regular_14d_sampling": bool(X.groupby(["scenario_id", "node_id"]).t.apply(lambda s: (np.diff(np.sort(s.to_numpy())) == 14).all()).all()), "rows_per_node": sorted(set(X.groupby(["scenario_id", "node_id"]).size())), "eval_rows_after_lag_filter": int(T.valid_rows(X).sum()),
    "nan_share_clean": float(X[cols].isna().to_numpy().mean()), "sha256": open(os.path.join(HERE, "data", "planb_ood.sha256")).read().split("\n")[0].split()[0][:16]}
res["split"]["t_range"] = [int(X.t.min()), int(X.t.max())]
os.makedirs(os.path.join(HERE, "results"), exist_ok=True); json.dump(res, open(os.path.join(HERE, "results", "audit.json"), "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str)[:6000])
