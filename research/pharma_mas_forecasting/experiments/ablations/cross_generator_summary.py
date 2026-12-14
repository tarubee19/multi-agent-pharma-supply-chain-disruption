"""Phase 6 Task 4: unified cross-generator / cross-family summary from stored result tables (no model evaluation).
Writes results/final/cross_generator_summary.md and cross_generator_h30.csv.
    python .../cross_generator_summary.py"""
import os, re, glob, json, numpy as np, pandas as pd
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); F = os.path.join(PKG, "results", "final"); LOGS = os.path.abspath(os.path.join(PKG, "..", "..", "logs"))
SETS = [("G1 GBM (5 seeds, test)", "consolidated_results.csv", "paired_contrasts.csv"), ("G2 GBM retrain (3 seeds, test)", "g2_retrain_consolidated.csv", "g2_retrain_contrasts.csv"),
        ("G2 GBM confirm (3 seeds, FRESH split)", "g2_confirm_consolidated.csv", "g2_confirm_contrasts.csv"), ("GRU original (1 seed, fixed budget)", "gru_consolidated.csv", "gru_contrasts.csv")]
if os.path.exists(os.path.join(F, "grufair_consolidated.csv")): SETS.append(("GRU fair budget (val-selected)", "grufair_consolidated.csv", "grufair_contrasts.csv"))
ARCH = ["A", "A_aug", "E_aug", "D", "F"]; rows = []; md = ["# Cross-generator / cross-family summary (H=30 unless stated; log loss, lower is better)\n"]
for nm, cf, kf in SETS:
    T = pd.read_csv(os.path.join(F, cf)); T = T[T.H == 30]; C = pd.read_csv(os.path.join(F, kf)); C = C[(C.H == 30)]
    for av in (100, 75, 50, 25):
        t = T[T.availability_pct == av].set_index("architecture").log_loss_mean; r = dict(set=nm, availability_pct=av, **{a: t.get(a, np.nan) for a in ARCH})
        for b in ("A_aug", "E_aug"):
            c = C[(C.family == "primary") & (C.availability_pct == av) & (C.B == b)]; r[f"D-{b}"] = float(c["diff"].iloc[0]) if len(c) else np.nan
        r["A_aug-A"] = r["A_aug"] - r["A"]; r["D-F"] = r["D"] - r["F"]; rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(F, "cross_generator_h30.csv"), index=False)
md.append("## Forecasting and robustness to missing feeds (H=30)\n\n| Set | Avail. | A | A_aug | E_aug | D | F | D-A_aug | D-E_aug | A_aug-A (failure-aware gain) |\n|---|---|---|---|---|---|---|---|---|---|")
for _, r in R.iterrows(): md.append(f"| {r['set']} | {r.availability_pct}% | " + " | ".join(f"{r[k]:.4f}" for k in ("A", "A_aug", "E_aug", "D", "F")) + f" | {r['D-A_aug']:+.5f} | {r['D-E_aug']:+.5f} | {r['A_aug-A']:+.4f} |")
a = pd.read_csv(os.path.join(F, "equivalence_audit.csv")); md.append("\n## Classification of the 32 primary contrasts per set (Holm over 32; margin = frozen G1 margin)\n\n| Set | superior | inferior | equivalent | inconclusive |\n|---|---|---|---|---|")
for s, g in a.groupby("results_set"): md.append(f"| {s} | {(g.classification=='superior').sum()} | {(g.classification=='inferior').sum()} | {(g.classification=='equivalent').sum()} | {(g.classification=='inconclusive').sum()} |")
try:
    c = pd.read_csv(os.path.join(F, "corruption_replication.csv")); c = c[(c.H == 30)]
    g = c.groupby(["A", "B"]).agg(mean_diff=("diff", "mean"), cells=("diff", "size"), negligible=("verdict", lambda v: v.str.contains("negligible").sum())).reset_index()
    md.append("\n## Robustness to corrupted feeds (G1, H=30, 5 seeds, 2 draws; damage difference D - comparator; negative = D less damage; mean over feeds x conditions)\n\n| comparator | mean diff | cells | cells flagged 'practically negligible' |\n|---|---|---|---|")
    for _, r in g.iterrows(): md.append(f"| {r.B} | {r.mean_diff:+.5f} | {r.cells} | {r.negligible} |")
except Exception as e: md.append(f"\n(corruption summary unavailable: {e})")
def logtime(pat):
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGS, pat))):
        t = open(f).read(); m = re.search(r"agents fitted (\d+) s", t); out[os.path.basename(f)] = int(m.group(1)) if m else None
    return out
md.append("\n## Distribution shift\nFrozen G1 models scored on G2 test (calibrators from G1 val): AUROC about 0.52-0.56 vs about 0.70 in-distribution; log loss worse than the constant base rate (H30 about 0.22 vs 0.1957). Reported as shift, not as an architectural comparison. `results/final/g2_frozen_consolidated.csv`.")
md.append("\n## Computational cost (wall-clock, measured on a shared 4-core container; heavily affected by concurrent jobs, so compare orders of magnitude only)\n\nSpecialist-agent fitting time per seed (s), from `logs/q_*train_*.log`: " + json.dumps({"G2 GBM": logtime("q_g2train_*.log"), "GRU fixed": logtime("q_gru_train_*.log"), "GRU fair": logtime("q_fair_train_*.log")}))
fl = glob.glob(os.path.join(PKG, "results", "grufair", "fitlog_*.json"))
if fl:
    L = pd.concat([pd.DataFrame(json.load(open(f))).assign(file=os.path.basename(f)) for f in fl]); ch = L[L.chosen]
    md.append("\n## GRU fair-budget convergence and complexity (chosen fits)\n\n| file | fits | median best epoch | share reaching epoch cap (30) | hidden 48 / 96 chosen | median params | total train seconds (both hidden sizes) |\n|---|---|---|---|---|---|---|")
    for f, g in ch.groupby("file"): md.append(f"| {f} | {len(g)} | {g.best_epoch.median():.0f} | {(g.epochs_run>=30).mean():.2f} | {(g.hidden==48).sum()} / {(g.hidden==96).sum()} | {int(g.params.median())} | {L[L.file==f].seconds.sum():.0f} |")
open(os.path.join(F, "cross_generator_summary.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))
