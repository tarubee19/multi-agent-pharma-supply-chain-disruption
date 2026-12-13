"""Paired network-level statistics on saved predictions (test or any split), per horizon, Holm-corrected within horizon.
    python research/pharma_mas_forecasting/experiments/architectures/stats_compare.py [split]
Writes results/statistical_analysis/paired_<split>.csv and per_type_<split>.csv."""
import os, sys, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from mapsc.forecast.labels import build_node_labels

CACHE = A.CACHE.replace("tables", ""); OUT = os.path.join(A.PKG, "results", "statistical_analysis"); os.makedirs(OUT, exist_ok=True)
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
PAIRS = [("D", "A"), ("D", "C3_gbm"), ("D", "C2_lr"), ("D", "C1_mean"), ("D", "E_single_agent"), ("E_single_agent", "A"), ("C3_gbm", "A"),
         ("C2_lr", "A"), ("D", "D_clean_trained"), ("D", "D_no_corroboration"), ("D", "D_no_contradiction"), ("D", "D_no_staleness"),
         ("D", "D_no_missing"), ("D", "D_no_followup"), ("D", "D_b0"), ("D", "D_b6"), ("A", "A_aug"), ("D", "A_aug")]

HEADLINE = {("D", "A"), ("D", "C3_gbm"), ("D", "E_single_agent"), ("E_single_agent", "A"), ("D", "A_aug"), ("C3_gbm", "A")}


def main():
    X = A.table(SPLIT); P = joblib.load(os.path.join(CACHE, "arch_preds.joblib"))["preds"]
    rows = []
    for H in A.HORIZONS:
        y = X[f"y{H}"].to_numpy(); mk = y >= 0; pb = EM.PairedBoot(X.scenario_id.to_numpy()[mk], y[mk], B=1000, B_rank=100, seed=H)
        fam = {}
        for a, b in PAIRS:
            if (SPLIT, H, a) not in P or (SPLIT, H, b) not in P: continue
            kinds = ("log_loss", "brier", "auroc", "auprc") if (a, b) in HEADLINE else ("log_loss", "brier")
            r = pb.compare(P[(SPLIT, H, a)][mk].astype(float), P[(SPLIT, H, b)][mk].astype(float), kinds=kinds)
            for m, v in r.items():
                rows.append(dict(split=SPLIT, H=H, a=a, b=b, metric=m, **v)); 
                if m == "log_loss": fam[f"{a}|{b}"] = v["p_boot"]
        hp = EM.holm(fam)
        for r in rows:
            if r["H"] == H and r["metric"] == "log_loss": r["p_holm"] = hp.get(f"{r['a']}|{r['b']}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"paired_{SPLIT}.csv"), index=False)
    # per disruption type (type of the NEXT onset for positive rows; negatives shared) : AUPRC-free, use log-loss on type-specific positives + all negatives
    lab = build_node_labels(A.DATA_ROOT if not SPLIT.startswith("holdout") else A.HOLDOUT_ROOT, SPLIT)["onsets"]
    typ = {(s, n, d): t for s, n, d, t in zip(lab.scenario_id, lab.node_id, lab.onset_day, lab.event_type)}
    nxt = X.t.to_numpy() + X.days_to_onset.to_numpy()
    X = X.assign(otype=[typ.get((s, n, d), None) if dd > 0 else None for s, n, d, dd in zip(X.scenario_id, X.node_id, nxt, X.days_to_onset)])
    out = []
    for H in A.HORIZONS:
        y = X[f"y{H}"].to_numpy(); mk = y >= 0
        for ty in sorted(set(X.otype.dropna())):
            m = mk & ((y == 0) | (X.otype == ty).to_numpy())
            if (m & (y == 1)).sum() < 30: continue
            for k in ("A", "D", "C3_gbm", "E_single_agent"):
                if (SPLIT, H, k) in P:
                    out.append(dict(H=H, type=ty, model=k, n_pos=int((m & (y == 1)).sum()), **{kk: v for kk, v in EM.forecast_metrics(y[m], P[(SPLIT, H, k)][m].astype(float)).items() if kk in ("auroc", "auprc", "log_loss")}))
    pd.DataFrame(out).to_csv(os.path.join(OUT, f"per_type_{SPLIT}.csv"), index=False)

if __name__ == "__main__":
    main()
