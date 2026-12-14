"""Phase 6 Task 2: statistical audit of every superiority / equivalence claim. Reads the stored contrast tables only (no new model evaluation, no holdout).
For each primary-family cell (D vs A_aug, D vs E_aug; 4 availabilities x 4 horizons) it reports NOMINAL and HOLM-ADJUSTED p-values (family = the 32 cells of one results set),
the 95% CI, the margin, the smallest symmetric margin that WOULD have supported equivalence (delta_min = max |90% CI end|; margin-free summary) and a four-way classification:
  superior/inferior (Holm-adjusted two-sided test vs 0) | practically meaningful (90% CI wholly beyond +-delta) | equivalent (Holm-adjusted TOST) | inconclusive.
    python .../equivalence_audit.py   ->  results/final/equivalence_audit.csv, equivalence_audit_summary.csv"""
import os, sys, json, numpy as np, pandas as pd
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); F = os.path.join(PKG, "results", "final")
SETS = {"G1_gbm_5seeds": "paired_contrasts.csv", "G2_gbm_retrain": "g2_retrain_contrasts.csv", "G2_confirm_FRESH_split": "g2_confirm_contrasts.csv", "G2_frozen_transfer": "g2_frozen_contrasts.csv", "GRU_original_1seed": "gru_contrasts.csv"}
if os.path.exists(os.path.join(F, "grufair_contrasts.csv")): SETS["GRU_fair"] = "grufair_contrasts.csv"
MG2 = json.load(open(os.path.join(F, 'margin_g2.json')))
rows = []
for name, fn in SETS.items():
    C = pd.read_csv(os.path.join(F, fn)); C = C[C.family == "primary"].copy()
    pz = "p_two_way" if "p_two_way" in C.columns else "p_zero"
    for _, r in C.iterrows():
        lo90 = r.get("lo90", np.nan); hi90 = r.get("hi90", np.nan)
        dmin = max(abs(lo90), abs(hi90)) if not np.isnan(lo90) else np.nan
        sig = r.p_zero_holm < .05; equiv = r.p_tost_holm < .05
        beyond = (not np.isnan(lo90)) and (lo90 > r.delta or hi90 < -r.delta)
        cls = ("superior" if r["diff"] < 0 else "inferior") if sig else ("equivalent" if equiv else "inconclusive")
        rows.append(dict(results_set=name, availability_pct=r.availability_pct, H=r.H, B=r.B, diff=r["diff"], lo95=r.lo, hi95=r.hi, delta=r.delta, delta_min_90=dmin, delta_min_over_delta=dmin / r.delta if dmin == dmin else np.nan,
                         p_zero_nominal=r[pz], p_zero_holm=r.p_zero_holm, p_tost_nominal=r.p_tost, p_tost_holm=r.p_tost_holm, stat_sig_holm=sig, practically_meaningful=(beyond if dmin == dmin else None), equivalent_holm=equiv, classification=cls,
                         delta_g2native=MG2[str(r.H)]['delta_logloss_per_1pp'], equiv_at_g2native_CIbased_unadjusted=(bool(dmin < MG2[str(r.H)]['delta_logloss_per_1pp']) if dmin == dmin else None), sig_and_negligible=bool(sig and abs(r["diff"]) < r.delta), nominal_sig_only=bool((r[pz] < .05) and not sig)))
A = pd.DataFrame(rows); A.to_csv(os.path.join(F, "equivalence_audit.csv"), index=False)
S = A.groupby(["results_set", "B"]).agg(cells=("diff", "size"), superior=("classification", lambda x: (x == "superior").sum()), inferior=("classification", lambda x: (x == "inferior").sum()), equivalent=("classification", lambda x: (x == "equivalent").sum()),
        inconclusive=("classification", lambda x: (x == "inconclusive").sum()), nominal_p_lt_05=("p_zero_nominal", lambda x: (x < .05).sum()), nominal_only=("nominal_sig_only", "sum"), practically_meaningful=("practically_meaningful", "sum"),
        max_abs_diff=("diff", lambda x: np.abs(x).max()), median_dmin_over_delta=("delta_min_over_delta", "median"), max_dmin_over_delta=("delta_min_over_delta", "max")).reset_index()
S.to_csv(os.path.join(F, "equivalence_audit_summary.csv"), index=False); pd.set_option("display.width", 250); print(S.round(3).to_string())
