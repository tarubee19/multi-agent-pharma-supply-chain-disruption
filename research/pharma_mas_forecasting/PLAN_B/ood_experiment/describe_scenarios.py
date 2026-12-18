"""Model-free descriptors of each OOD scenario (no model is loaded): share of feature cells changed/NaN-ed, hidden units per specialist vs the maximum used in masking training. 
  python -W ignore .../describe_scenarios.py   -> results/scenario_descriptors.csv"""
import os, sys, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))); os.environ["GEN"] = "g2"
import numpy as np, pandas as pd
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.PLAN_B.training import masking as K
from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
HERE = os.path.dirname(os.path.abspath(__file__)); X0 = pd.read_parquet(os.path.join(HERE, "data", "planb_ood.parquet")); cols = A.feature_cols(X0); groups, _ = A.specialist_columns(cols); sc = json.load(open(os.path.join(HERE, "noise_scales.json")))["scales"]
valid = T.valid_rows(X0); rows = []; num = [c for c in cols if c not in T.STATIC]; nets, inv = T.net_index(X0)
for nm in T.SCENARIOS:
    Xd, info = T.build_scenario(X0, cols, nm, 2, sc); Xd = Xd[valid]; Xc = X0[valid]; a = Xc[num].to_numpy(np.float32); b = Xd[num].to_numpy(np.float32)
    newnan = (np.isnan(b) & ~np.isnan(a)).mean(); chg = ((a != b) & ~(np.isnan(a) & np.isnan(b))).mean(); r = dict(scenario=nm, mechanism=T.MECH.get(nm, "clean"), share_cells_changed=float(chg), share_cells_newly_NaN=float(newnan))
    # per specialist: mean / max hidden-or-replaced signal-unit count among units in that specialist vs the training maximum n_hide(.75)
    for s, c in groups.items():
        un = K.units(c); nu = len(un); hid = np.zeros(len(nets))
        if nm.startswith("corr"):
            G = T.all_groups(cols); uu = T.feature_units(cols)
            hid = np.array([sum(info.loc[n, g] for g, us in G.items() for u in us if u in un and u in uu) for n in nets], float) if False else np.array([sum(bool(info.loc[n, g]) * len([u for u in G[g] if u in un]) for g in G) for n in nets], float)
        r[f"{s}_units"] = nu; r[f"{s}_train_max_hidden"] = K.n_hide(0.75, nu); r[f"{s}_mean_hidden"] = float(hid.mean()) if nm.startswith("corr") else np.nan; r[f"{s}_max_hidden"] = float(hid.max()) if nm.startswith("corr") else np.nan
        r[f"{s}_share_networks_beyond_train_max"] = float((hid > K.n_hide(0.75, nu)).mean()) if nm.startswith("corr") else np.nan
    rows.append(r)
d = pd.DataFrame(rows); os.makedirs(os.path.join(HERE, "results"), exist_ok=True); d.to_csv(os.path.join(HERE, "results", "scenario_descriptors.csv"), index=False)
print(d[["scenario", "mechanism", "share_cells_changed", "share_cells_newly_NaN"]].round(4).to_string()); print(d.filter(regex="scenario|beyond").round(3).to_string())
