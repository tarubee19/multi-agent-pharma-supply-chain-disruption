"""Build cached as-of feature+label tables. Train: biweekly days (t=6 mod 14, as Phase 3). Others: weekly days.
   python research/pharma_mas_forecasting/experiments/baselines/build_tables.py train val test ...
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src", "adapters")))
import numpy as np
import mapsc_adapter as A

if __name__ == "__main__":
    for s in sys.argv[1:]:
        t0 = time.time()
        days = np.arange(6, 730, 14) if s == "train" else np.arange(6, 730, 7)
        X = A.table(s, days=days)
        print(s, X.shape, round(time.time() - t0), "s", flush=True)
