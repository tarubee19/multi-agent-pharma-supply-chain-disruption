"""Task 4 (Phase 4): prespecified practical equivalence margin, derived on VALIDATION only (no test, no holdout, no generator-2 data).
Operational anchor: an early-warning system with a fixed alert budget (alert rate 5% of node-days). A difference between two architectures is
practically negligible if it changes the share of positive node-days captured by the alerts (sensitivity at 5% alert rate) by less than 1 percentage point.
Mapping log loss -> sensitivity: the empirical exchange rate observed between the centralised model trained on complete data (A) and the failure-trained one (A_aug)
under persistent feed failures q in {.25,.5,.75} (the effect the study is about), pooled over 5 seeds:  delta_H = 1pp * mean(dLL) / mean(dSensitivity_pp).
Output: results/final/margin.json (FROZEN before any Phase-4 result is looked at)."""
import os, sys, json, numpy as np, joblib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
PRE = os.environ.get("PRE", ""); NSEED = int(os.environ.get("NSEED", "5")); OUTF = os.environ.get("OUTF", "margin.json")   # PRE=g2_ NSEED=3 OUTF=margin_g2.json: the SAME rule applied independently to G2 validation (sensitivity analysis; the frozen G1 margin.json is untouched)
CACHE = A.CACHE.replace("tables", ""); va = A.table("val", gen="g2") if PRE == "g2_" else A.table("val"); R = {H: dict(dll=[], dsens=[]) for H in A.HORIZONS}
def sens(p, y, frac=0.05):
    m = y >= 0; p, y = p[m], y[m]; thr = np.quantile(p, 1 - frac); return float(((p >= thr) & (y == 1)).sum() / max((y == 1).sum(), 1))
for seed in range(NSEED):
    b = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if seed == 0 else f"arch_bundle_seed{seed}.joblib"))); c = INF.Cache(b, va)
    for q in (0.25, 0.5, 0.75):
        av = SY.avail_matrix(va, q, 5000 + seed)
        for H in A.HORIZONS:
            v = INF.variants(b, va, H, avail=av, cache=c, key=f"m{q}", which=("A",)); y = va[f"y{H}"].to_numpy(); mk = y >= 0
            ll = {k: float(EM.logloss_vec(y[mk], EM.clip(v[k][mk])).mean()) for k in ("A", "A_aug")}
            R[H]["dll"].append(ll["A"] - ll["A_aug"]); R[H]["dsens"].append(100 * (sens(v["A_aug"], y) - sens(v["A"], y)))
    print("seed", seed, "done", flush=True)
out = {}
for H in A.HORIZONS:
    dll, ds = float(np.mean(R[H]["dll"])), float(np.mean(R[H]["dsens"])); out[str(H)] = dict(mean_dLL_A_minus_Aaug=dll, mean_dSens_pp=ds, delta_logloss_per_1pp=dll / ds if ds > 0 else None)
out["rule"] = "delta_H = log-loss change equivalent to 1 percentage point of sensitivity at 5% alert rate (validation, A vs A_aug, q in {.25,.5,.75}, 5 seeds)"
json.dump(out, open(os.path.join(A.PKG, "results", "final", OUTF), "w"), indent=1); print(json.dumps(out, indent=1))
