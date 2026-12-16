"""Train all specialist candidates (S-fixed levels + S-random; clean is Plan A's own specialist) for one seed on G2 and cache them.
    SEED=0 python -W ignore research/pharma_mas_forecasting/PLAN_B/training/train_candidates.py   (SMOKE=1 for a tiny check)"""
import os, sys, time, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
os.environ.setdefault("GEN", "g2")
import numpy as np, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.PLAN_B.training import specialists as SP
CACHE = A.CACHE.replace("tables", ""); SEED = int(os.environ.get("SEED", "0")); SMOKE = bool(os.environ.get("SMOKE"))
log = lambda *a: print(time.strftime("%H:%M:%S"), "planb cand seed", SEED, *a, flush=True)
if __name__ == "__main__":
    tr = A.table("train", days=np.arange(6, 730, 14)); cols = A.feature_cols(tr); groups_c, _ = A.specialist_columns(cols); Y = SY.labels(tr); g = tr.scenario_id.to_numpy()
    if SMOKE:
        keep = np.isin(g, np.unique(g)[:60]); tr = tr[keep].reset_index(drop=True); Y = SY.labels(tr); g = tr.scenario_id.to_numpy()
    out = {}; t0 = time.time()
    for s, c in groups_c.items():
        for cid in SP.candidate_ids(c):
            if cid == "clean": continue
            r = SP.train_candidate(s, c, cid, tr, g, Y, SEED, hseed=10_000 + 17 * SEED + hash(s) % 997 if False else 10_000 + 17 * SEED + list(groups_c).index(s))
            out[(s, cid)] = r; log(s, cid, r["info"], round(time.time() - t0), "s")
    joblib.dump(out, os.path.join(CACHE, f"planb_g2_cands_seed{SEED}{'_smoke' if SMOKE else ''}.joblib")); log("saved")
