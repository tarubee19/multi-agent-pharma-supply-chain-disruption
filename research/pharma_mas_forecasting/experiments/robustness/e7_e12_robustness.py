"""E7 (availability), E8 (noisy / delayed / contradictory signals), E10 (follow-up budget), E11 (specialist removal), E12 (early warning).
All use the SAME frozen bundle and the validation-fitted calibrators/thresholds of e2_e5_evaluate.py (no re-tuning, no recalibration).
Split used: `test` (development reporting). The final holdout is evaluated only by final_holdout.py.
    python research/pharma_mas_forecasting/experiments/robustness/e7_e12_robustness.py [split]
"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.src.coordination.coordinator import contradictions
from mapsc.forecast.dataset import load_tables, perturb_tables
from mapsc.forecast.labels import build_node_labels

CACHE = A.CACHE.replace("tables", ""); OUT = os.path.join(A.PKG, "results", "robustness"); os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
WHICH_MAIN = ("A", "A_aug", "C", "D", "E")


def calibrated(bundle_cal, H, k, p):
    if k.startswith("B_"):
        p = np.nan_to_num(p, nan=0.03)
    cc = bundle_cal["cal"][(H, k)]; return cc.predict(p) if cc else p


def inject_decoys(tables, rate, seed=0):
    """Contradictory evidence: copy a share `rate` of real leading alerts onto a DIFFERENT node of the same network at a random
    time (misattributed official-looking alerts that are NOT followed by an onset). Observable columns only are affected."""
    rng = np.random.default_rng(seed); t = dict(tables); a = t["alerts_v2"]
    lead = a[a.reported_category.isin(["warning_letter", "inspection_findings", "corrective_action", "quality_deviation", "financial_distress"])
             & (a.entity_type == "supplier") & a.duplicate_of.isna()]
    pick = lead.sample(frac=rate, random_state=seed).copy()
    nodes = {s: g for s, g in tables["nodes_v2"].groupby("scenario_id").node_id}
    pick["entity_text"] = [rng.choice(nodes[s].to_numpy()) for s in pick.scenario_id]; pick["entity"] = pick.entity_text
    shift = rng.integers(-200, 200, len(pick)); base = pick.observation_time.to_numpy()
    new = np.clip(base + shift, 5, 729)
    d = new - base
    for c in ("event_time", "publication_time", "ingestion_time", "observation_time"):
        pick[c] = pick[c].to_numpy() + d
    pick["alert_id"] = pick.alert_id + 10_000_000
    t["alerts_v2"] = pd.concat([a, pick], ignore_index=True)
    return t


def main():
    bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib")); bc = joblib.load(os.path.join(CACHE, "arch_preds.joblib"))
    X = A.table(SPLIT); cache = INF.Cache(bundle, X); rows = []
    # ------------------------------------------------------------------ E7 availability
    for q in (0.0, 0.1, 0.25, 0.5):
        for seed in ((0,) if q == 0 else (0, 1, 2)):
            av = SY.avail_matrix(X, q, 1000 + seed)
            for H in A.HORIZONS:
                v = INF.variants(bundle, X, H, avail=av, cache=cache, key=f"q{q}s{seed}", which=WHICH_MAIN)
                y = X[f"y{H}"].to_numpy(); mk = y >= 0
                for k, p in v.items():
                    pc = calibrated(bc, H, k, p)
                    r = EM.forecast_metrics(y[mk], pc[mk]); r.update(exp="E7", q=q, seed=seed, H=H, model=k); rows.append(r)
                if seed == 0 and q in (0.0, 0.25, 0.5):
                    joblib.dump({k: calibrated(bc, H, k, p) for k, p in v.items()}, os.path.join(CACHE, f"e7_preds_q{q}_H{H}.joblib"))
            log("E7 q", q, "seed", seed)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e7_availability.csv"), index=False)
    # ------------------------------------------------------------------ E10 budget + E11 ablations/specialist removal (clean + 0.25)
    rows = []
    for H in A.HORIZONS:
        y = X[f"y{H}"].to_numpy(); mk = y >= 0
        v = INF.variants(bundle, X, H, cache=cache, which=("D", "ABL", "BUD"))
        for k, p in v.items():
            r = EM.forecast_metrics(y[mk], calibrated(bc, H, k, p)[mk]); r.update(exp="E10/E11", H=H, model=k, removed="none"); rows.append(r)
        for j, s in enumerate(SY.SPECS):
            av = np.ones((len(X), 6), np.float32); av[:, j] = 0
            vv = INF.variants(bundle, X, H, avail=av, cache=cache, key=f"rm{s}", which=("D", "C", "A_aug"))
            for k, p in vv.items():
                r = EM.forecast_metrics(y[mk], calibrated(bc, H, k, p)[mk]); r.update(exp="E11-specialist-removal", H=H, model=k, removed=s); rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e10_e11.csv"), index=False)
    log("E10/E11 done")
    # ------------------------------------------------------------------ E8 perturbations (rebuild as-of features)
    base_tabs = load_tables(A.DATA_ROOT, SPLIT); rows = []
    cases = {"drop20": dict(drop_num=0.2, drop_alert=0.2, delay=0), "drop40": dict(drop_num=0.4, drop_alert=0.3, delay=0),
             "delay10": dict(drop_num=0, drop_alert=0, delay=10), "delay20": dict(drop_num=0, drop_alert=0, delay=20),
             "both": dict(drop_num=0.4, drop_alert=0.3, delay=10)}
    for name in list(cases) + ["decoy10", "decoy30"]:
        if name.startswith("decoy"):
            tabs = inject_decoys(base_tabs, float(name[5:]) / 100)
        else:
            tabs = perturb_tables(base_tabs, seed=7, **cases[name])
        Xp = A.table(SPLIT, tables=tabs, tag=f"{SPLIT}_{name}"); cp = INF.Cache(bundle, Xp)
        assert len(Xp) == len(X) and (Xp[A.KEYS].to_numpy() == X[A.KEYS].to_numpy()).all(), "row alignment"
        con_rate = float(np.mean(sum(contradictions(Xp).values()) > 0))
        for H in A.HORIZONS:
            v = INF.variants(bundle, Xp, H, cache=cp, key=name, which=WHICH_MAIN); y = Xp[f"y{H}"].to_numpy(); mk = y >= 0
            for k, p in v.items():
                r = EM.forecast_metrics(y[mk], calibrated(bc, H, k, p)[mk]); r.update(exp="E8", case=name, H=H, model=k, contradiction_flag_rate=con_rate); rows.append(r)
            joblib.dump({k: calibrated(bc, H, k, p) for k, p in v.items()}, os.path.join(CACHE, f"e8_preds_{name}_H{H}.joblib"))
        log("E8", name)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e8_perturbation.csv"), index=False)
    base_con = float(np.mean(sum(contradictions(X).values()) > 0)); json.dump(dict(base_contradiction_flag_rate=base_con), open(os.path.join(OUT, "e8_base.json"), "w"))
    log("done")

if __name__ == "__main__":
    main()
