"""Generate the independent OOD evaluation population with the EXISTING validated G2 generator and a NEW seed (never used before).
Writes only inside PLAN_B/ood_experiment/data/ (git-ignored by the repo's 'data' rule; regenerable and hash-recorded). 
  python research/pharma_mas_forecasting/PLAN_B/ood_experiment/gen_ood_split.py"""
import os, sys, time, hashlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
from research.pharma_mas_forecasting.src.generator2 import gen2
SEED, NNET = 20260808, 400
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(out, exist_ok=True)
t0 = time.time(); meta, df = gen2.generate(NNET, SEED)
df.to_parquet(os.path.join(out, "planb_ood.parquet")); meta.to_parquet(os.path.join(out, "planb_ood_meta.parquet"))
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
open(os.path.join(out, "planb_ood.sha256"), "w").write(f"{h(os.path.join(out,'planb_ood.parquet'))}  planb_ood.parquet\n{h(os.path.join(out,'planb_ood_meta.parquet'))}  planb_ood_meta.parquet\n")
print(df.shape, {f"y{H}": round(float((df[f'y{H}'] == 1).sum() / max((df[f'y{H}'] >= 0).sum(), 1)), 4) for H in gen2.HORIZONS}, round(time.time() - t0), "s")
