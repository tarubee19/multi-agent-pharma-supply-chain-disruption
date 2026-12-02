"""Score a split with the trained Early Warning Agent + the PIML-residual detector (for decision experiments)."""
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
from mapsc.features import cache  # noqa: E402

split = sys.argv[1]
d = cache("data", split)
agent = pickle.load(open("results/early_warning_agent.pkl", "rb"))
a = agent.predict(d)
L = d["link"]; li = {n: i for i, n in enumerate(L["names"])}
piml = np.maximum(0, 1 - L["X"][..., li["c_hat"]]) + np.maximum(0, L["X"][..., li["backlog_growth"]])
np.savez_compressed(f"results/exp1_{split}_scores.npz", link_risk=a["link_risk"], link_piml=piml.astype(np.float32))
L["meta"][["scenario_id", "link_id"]].to_parquet(f"results/{split}_link_meta.parquet")
print("scored", split)
