"""Failure-trained single all-information agent (E_aug) -- Phase 3, limitation 1.
Same protocol as D and A_aug (train_arch.py): train rows replicated for availability q in AUG_Q=(0,.2,.4) with the SAME persistent per-network
availability matrices (seeds 100+k+1000*SEED), the unavailable specialists' columns masked (NaN; tier/region -> 'UNK'); the single agent's base models
(basic+deep views, 3-fold network-grouped OOF, same fold assignment as the original) are trained on the masked stack; the meta-model (same GBMStacker
family, same features as E) is trained on the OOF findings of the masked stack. Validation is NOT used here (calibration is done in the evaluation script).
Reuses the existing seed bundle for column groups only; writes data/cache/e_aug_seed{SEED}.joblib. Never touches test/holdout.
    SEED=1 python .../train_e_aug.py
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.agents.specialist import SpecialistAgent, evidence_arrays
from research.pharma_mas_forecasting.src.fusion import meta as M
SEED = int(os.environ.get("SEED", "0")); FAMILY = os.environ.get("FAMILY", "gbm"); PRE = ("g2_" if os.environ.get("GEN") == "g2" else "") + (("grufair_" if os.environ.get("GRU_FAIR") == "1" else "gru_") if FAMILY == "gru" else ""); CACHE = os.path.join(A.PKG, "data", "cache"); AUG_Q = (0.0, 0.2, 0.4)
log = lambda *a: print(time.strftime("%H:%M:%S"), "E_aug seed", SEED, *a, flush=True)
bundle = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib")))
sysm = bundle["sysm"]; cols = sysm.cols
tr = A.table("train", days=np.arange(6, 730, 14)); Y = SY.labels(tr)
avs, mats = [], []
for k, q in enumerate(AUG_Q):
    av = SY.avail_matrix(tr, q, 100 + k + 1000 * SEED); avs.append(av); mats.append(SY.mask_columns(tr, av, sysm.groups))
stack = pd.concat(mats, ignore_index=True); del mats
Ys = {H: np.concatenate([Y[H]] * len(AUG_Q)) for H in A.HORIZONS}; g = np.concatenate([tr.scenario_id.to_numpy()] * len(AUG_Q))
if FAMILY == "gru":
    from research.pharma_mas_forecasting.src.agents.seq_specialist import SeqSpecialistAgent
    agent = SeqSpecialistAgent("all_aug", cols, "gru"); agent.stats = sysm.single.stats
else:
    agent = SpecialistAgent("all_aug", cols, "lgbm")
t0 = time.time()
oof = agent.fit_oof(stack, g, Ys, SEED); log("single agent fitted on masked stack", round(time.time() - t0), "s")
ev = evidence_arrays(stack, cols); out = dict(agent=agent, meta={})
for H in A.HORIZONS:
    sf = dict(basic=oof[("basic", H)], deep=oof[("deep", H)], **ev)
    from research.pharma_mas_forecasting.src.coordination.coordinator import logit
    thr_all = float(np.nanquantile(logit(sf["basic"]), 0.9))
    ef = SY.single_agent_features(sf, stack, H, thr_all); names = [k for k in ef if not k.startswith("_")]; m = Ys[H] >= 0
    out["meta"][H] = (M.GBMStacker(names=names, seed=SEED).fit({k: v[m] for k, v in ef.items() if k in names}, Ys[H][m]), thr_all)
    log("H", H, "meta trained")
joblib.dump(out, os.path.join(CACHE, f"{PRE}e_aug_seed{SEED}.joblib")); log("saved")

if FAMILY == "gru" and os.environ.get("GRU_FAIR") == "1":      # convergence / complexity / time record for the fair-budget protocol
    import json
    from research.pharma_mas_forecasting.src.agents import seq_specialist as _SS
    os.makedirs(os.path.join(A.PKG, "results", "grufair"), exist_ok=True)
    json.dump(_SS.FITLOG, open(os.path.join(A.PKG, "results", "grufair", "fitlog_eaug_seed" + str(SEED) + ".json"), "w"))
