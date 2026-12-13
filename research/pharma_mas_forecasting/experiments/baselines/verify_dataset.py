"""Dataset and leakage verification (writes data/reports/dataset_verification.json). Run after data generation.
Checks: documented vs actual counts; seed/network overlap across splits (incl. holdout); timestamp ordering; hidden columns
absent from model tables; as-of invariance (delete every record observed after t0 -> features for t<=t0 unchanged);
label consistency; feature partition equals the full feature set; prediction day not a feature; node_id not a feature."""
import os, sys, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from mapsc.forecast.dataset import load_tables
from mapsc.forecast.features import build_features
from mapsc.sim2.asof import is_hidden

SPLITS = ["train", "val", "test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal", "holdout_iid"]
DOC = dict(train=2000, val=400, test=400, test_ood_severe=200, test_ood_network=200, test_ood_noise=200, test_ood_signal=200)
rep = {}
root = lambda s: A.HOLDOUT_ROOT if s.startswith("holdout") else A.DATA_ROOT
sc = {s: pd.read_parquet(f"{root(s)}/{s}/scenarios.parquet") for s in SPLITS}
rep["counts"] = {s: dict(actual=len(sc[s]), documented=DOC.get(s, 400), ok=len(sc[s]) == DOC.get(s, 400)) for s in SPLITS}
seeds = {s: set(sc[s].seed) for s in SPLITS}
ov = {f"{a}|{b}": len(seeds[a] & seeds[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:] if len(seeds[a] & seeds[b])}
rep["network_seed_overlap_pairs_nonzero"] = ov
rep["note_overlap"] = "v2 networks reuse v1 seeds; non-zero pairs (if any) listed above are re-used networks across splits"
# timestamps
t = load_tables(root("val"), "val"); a = t["alerts_v2"]; s = t["signals"]
rep["timestamps"] = dict(
    alerts_obs_ge_ingestion=bool((a.observation_time >= a.ingestion_time).all()), alerts_ing_ge_pub=bool((a.ingestion_time >= a.publication_time).all()),
    signals_obs_ge_ingestion=bool((s.observation_time >= s.ingestion_time).all()),
    forecast_event_after_observation_share=float(((a.event_time > a.observation_time)).mean()))
# model tables: hidden columns, keys
va = A.table("val"); cols = A.feature_cols(va)
rep["hidden_columns_in_features"] = [c for c in cols if is_hidden(c)]
rep["forbidden_features"] = [c for c in cols if c in ("t", "node_id", "scenario_id", "days_to_onset") or c.startswith(("y", "label", "true"))]
g, orphan = A.specialist_columns(cols)
rep["partition"] = dict(n_features=len(cols), per_specialist={k: len(v) for k, v in g.items()}, orphans=orphan,
                        disjoint_and_complete=sorted(sum(g.values(), [])) == sorted(cols))
# as-of invariance on 8 validation networks
sids = sorted(va.scenario_id.unique())[:8]; t0 = 300
sub = va[va.scenario_id.isin(sids) & (va.t <= t0)].reset_index(drop=True)
tabs = {k: v[v.scenario_id.isin(sids)] for k, v in load_tables(root("val"), "val").items()}
cut = dict(tabs); cut["signals"] = tabs["signals"][tabs["signals"].observation_time <= t0]; cut["alerts_v2"] = tabs["alerts_v2"][tabs["alerts_v2"].observation_time <= t0]
days = np.arange(6, 730, 7); days = days[days <= t0]
F2 = build_features(cut, sub[["scenario_id", "node_id"]].drop_duplicates().reset_index(drop=True), days)
m = sub.merge(F2, on=["scenario_id", "node_id", "t"], suffixes=("", "_cut"))
fc = [c for c in cols if c not in ("tier", "region")]
diff = max(float(np.nanmax(np.abs(m[c].to_numpy(float) - m[c + "_cut"].to_numpy(float)))) if m[c].notna().any() else 0.0 for c in fc)
rep["asof_invariance"] = dict(rows=len(m), max_abs_feature_diff_after_deleting_future_records=diff, passed=bool(diff < 1e-5))
# label consistency / base rates
rep["base_rates"] = {s: {H: float((A.table(s)[f"y{H}"] == 1).sum() / max((A.table(s)[f"y{H}"] >= 0).sum(), 1)) for H in A.HORIZONS} for s in ["val", "test", "holdout_iid"] if s != "holdout_iid" or os.path.exists(os.path.join(A.CACHE, "holdout_iid.parquet"))}
os.makedirs(os.path.join(A.PKG, "data", "reports"), exist_ok=True)
json.dump(rep, open(os.path.join(A.PKG, "data", "reports", "dataset_verification.json"), "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str))
