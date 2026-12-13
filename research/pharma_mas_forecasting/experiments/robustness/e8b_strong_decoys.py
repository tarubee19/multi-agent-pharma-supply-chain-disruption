"""E8b: strong contradictory-evidence stress. Official-looking leading alerts are copied onto wrong nodes at 100% / 300% of the real leading-alert volume
(sampling with replacement). Same frozen bundle, calibrators and thresholds. Also reports how often the Coordinator's contradiction flags fire."""
import os, sys, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
from research.pharma_mas_forecasting.src.coordination.coordinator import contradictions
from mapsc.forecast.dataset import load_tables
CACHE = A.CACHE.replace("tables", "")
bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib")); bc = joblib.load(os.path.join(CACHE, "arch_preds.joblib"))
X = A.table("test"); tabs0 = load_tables(A.DATA_ROOT, "test"); rows = []
LEAD = ["warning_letter", "inspection_findings", "corrective_action", "quality_deviation", "financial_distress"]
def decoys(tabs, rate, seed=0):
    rng = np.random.default_rng(seed); t = dict(tabs); a = t["alerts_v2"]
    lead = a[a.reported_category.isin(LEAD) & (a.entity_type == "supplier") & a.duplicate_of.isna()]
    pick = lead.sample(n=int(rate * len(lead)), replace=True, random_state=seed).copy()
    nodes = {s: g.to_numpy() for s, g in tabs["nodes_v2"].groupby("scenario_id").node_id}
    pick["entity_text"] = [rng.choice(nodes[s]) for s in pick.scenario_id]; pick["entity"] = pick.entity_text
    d = np.clip(pick.observation_time.to_numpy() + rng.integers(-200, 200, len(pick)), 5, 729) - pick.observation_time.to_numpy()
    for c in ("event_time", "publication_time", "ingestion_time", "observation_time"):
        pick[c] = pick[c].to_numpy() + d
    pick["alert_id"] = np.arange(len(pick)) + 20_000_000
    t["alerts_v2"] = pd.concat([a, pick], ignore_index=True); return t
for name, rate in (("decoy100", 1.0), ("decoy300", 3.0)):
    Xp = A.table("test", tables=decoys(tabs0, rate), tag=f"test_{name}"); cp = INF.Cache(bundle, Xp)
    assert (Xp[A.KEYS].to_numpy() == X[A.KEYS].to_numpy()).all()
    con = float((sum(contradictions(Xp).values()) > 0).mean())
    for H in A.HORIZONS:
        v = INF.variants(bundle, Xp, H, cache=cp, key=name, which=("A", "C", "D", "E")); y = Xp[f"y{H}"].to_numpy(); mk = y >= 0
        for k, p in v.items():
            cc = bc["cal"][(H, k)]; pc = cc.predict(p) if cc else p
            r = EM.forecast_metrics(y[mk], pc[mk]); r.update(case=name, H=H, model=k, contradiction_flag_rate=con); rows.append(r)
    print(name, "contradiction flag rate", round(con, 4), flush=True)
d = pd.DataFrame(rows); d.to_csv(os.path.join(A.PKG, "results", "robustness", "e8b_strong_decoys.csv"), index=False)
print(d[d.H.isin([7, 30])].pivot_table(index="model", columns=["H", "case"], values="log_loss").round(4).to_string())
