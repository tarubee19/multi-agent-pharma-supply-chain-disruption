"""Re-run ONE ablation variant on the identical test subset and refresh its entries (used after the no_dependency_graph
zero-impact fix). Usage: python experiments/v2_p4_rerun_variant.py no_dependency_graph"""
import json
import sys
from multiprocessing import Pool

import joblib

sys.path.insert(0, "experiments"); sys.path.insert(0, ".")
import v2_p4_scenarios as s  # noqa: E402
v = sys.argv[1]
raw = joblib.load("results/v2/phase4/scenario_raw.joblib")
if "--summarise-only" in sys.argv:
    jobs = []
else:
    jobs = [("test", i, t, v, 150) for i in range(30) for t in (180, 450)]
if jobs:
    with Pool(2, initializer=s._init) as pool:
        new = pool.map(s._job, jobs, chunksize=5)
    assert not any("error" in r for r in new)
    raw["abl"] = [r for r in raw["abl"] if r["variant"] != v] + new
    joblib.dump(raw, "results/v2/phase4/scenario_raw.joblib", compress=3)
s.M["horizon_consistency"] = s.horizon_consistency()
s.summarise_all(raw)
s.M["reruns"] = [dict(variant=v, reason="scenarios whose only events were hidden by the ablation had NaN instead of 0 impact")]
s.save()
print(v, {q: s.M["ablations_test_subset"][v][q]["mean_pred"] for q in ("unmet_frac", "products_short", "sites_impaired")}, s.M["ablations_paired_vs_D"][v])
