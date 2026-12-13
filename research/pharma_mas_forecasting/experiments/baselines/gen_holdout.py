"""Generate the untouched final holdout (separately versioned extension 'v2x'): 400 IID networks with fresh seeds.
Uses mapsc.sim2.generate_v2.write_split UNCHANGED; only the split name (hence the seed namespace) is new.
Seeds derive from sha256('pharmanet-v1/holdout_iid/i') so no network can coincide with any existing split
(overlap is verified by experiments/baselines/verify_dataset.py).
    python research/pharma_mas_forecasting/experiments/baselines/gen_holdout.py
"""
import os, sys, json, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src", "adapters")))
import mapsc_adapter as A  # noqa: E402
from mapsc.sim2 import generate_v2 as G  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    G.write_split(A.HOLDOUT_ROOT, "holdout_iid", "iid", 400, {}, workers=4)
    json.dump(dict(name="PharmaNet-Disrupt v2x holdout", split="holdout_iid", regime="iid", n=400, knobs={},
                   seconds=round(time.time() - t0, 1)), open(os.path.join(A.HOLDOUT_ROOT, "holdout_meta.json"), "w"), indent=1)
