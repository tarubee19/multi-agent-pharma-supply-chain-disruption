"""Train all architecture components (specialists with out-of-fold findings, meta-models, A_aug) and save the bundle.
Protocol (RESEARCH_DECISIONS D5/D6): specialists/E-agent: 3-fold network-grouped OOF on TRAIN; meta-models trained on OOF
train findings (with persistent per-network availability augmentation, q in {0,.2,.4}); VAL used only for follow-up budget
selection, calibration and early checks. TEST/OOD/holdout are never used here.
    python research/pharma_mas_forecasting/experiments/architectures/train_arch.py
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import system as SY
from research.pharma_mas_forecasting.src.coordination.coordinator import Coordinator, SPECS, logit, FUNCS
from research.pharma_mas_forecasting.src.fusion import meta as M
from research.pharma_mas_forecasting.src.forecasting import learners, calibrate
from research.pharma_mas_forecasting.src.evaluation import metrics as EM

CACHE = os.path.join(A.PKG, "data", "cache"); log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
SEED = int(os.environ.get("SEED", "0")); FAMILY = os.environ.get("FAMILY", "gbm"); PRE = ("g2_" if os.environ.get("GEN") == "g2" else "") + (("grufair_" if os.environ.get("GRU_FAIR") == "1" else "gru_") if FAMILY == "gru" else "")
BUDGETS = (0, 1, 2, 3, 6)
AUG_Q = (0.0, 0.2, 0.4)


def coord_feats(sysm, X, H, find, avail, funcs=FUNCS, budget=2, coord=None):
    c = coord or Coordinator(budget=budget, funcs=funcs); c.thr = sysm.thr
    return c.coordinate(H, find, avail, X)


def main():
    tr, va = A.table("train", days=np.arange(6, 730, 14)), A.table("val")
    if os.environ.get("SMOKE"):
        tr = tr[tr.scenario_id.isin(sorted(tr.scenario_id.unique())[:60])].reset_index(drop=True)
        va = va[va.scenario_id.isin(sorted(va.scenario_id.unique())[:30])].reset_index(drop=True)
    t0 = time.time(); sysm = SY.AgentSystem(learner="gru" if FAMILY == "gru" else "lgbm", family=FAMILY).fit_agents(tr, seed=SEED); log("agents fitted", round(time.time() - t0), "s")
    Ytr, Yva = SY.labels(tr), SY.labels(va)
    pred_va = sysm.predict_all(va)
    sysm.thr = {}                                        # H -> spec -> threshold ; plus 'all'
    bundle = dict(sysm=sysm, meta={}, choice={}, aug_model={}, calib={})
    bundle["family"] = FAMILY
    if FAMILY == "gru":                       # centralised GRUs: clean-trained and failure-trained (same augmentation as D / A_aug / E_aug)
        from research.pharma_mas_forecasting.src.agents.seq_specialist import SeqCentral
        t1 = time.time(); Yd = {H: Ytr[H] for H in A.HORIZONS}; plain = SeqCentral("all", sysm.cols).fit(tr, Yd, SEED)
        stack = pd.concat([SY.mask_columns(tr, SY.avail_matrix(tr, q, 100 + k + 1000 * SEED), sysm.groups) for k, q in enumerate(AUG_Q)], ignore_index=True)
        aug = SeqCentral("all", sysm.cols); aug.stats = plain.stats; aug = aug.fit(stack, {H: np.concatenate([Ytr[H]] * len(AUG_Q)) for H in A.HORIZONS}, SEED); del stack
        bundle["gru_central"] = dict(plain=plain, aug=aug); log("centralised GRUs trained", round(time.time() - t1), "s")
    for H in A.HORIZONS:
        t1 = time.time()
        ftr = sysm.findings(tr, H=H, oof=sysm.oof)
        c = Coordinator(); c.fit_thresholds(H, {s: logit(ftr["basic"][:, j]) for j, s in enumerate(SPECS)})
        sysm.thr[H] = c.thr[H]
        c.thr = sysm.thr
        sf_tr = sysm.single_findings(tr, H, oof=sysm.oof); thr_all = float(np.nanquantile(logit(sf_tr["basic"]), 0.9))
        # --- augmented meta training set
        sets = []
        for k, q in enumerate(AUG_Q):
            av = SY.avail_matrix(tr, q, 100 + k + 1000 * SEED)
            sets.append((av, ))
        def build(funcs, budget):
            fs = []
            for (av,) in sets:
                cc = Coordinator(budget=budget, funcs=funcs); cc.thr = sysm.thr
                fs.append(cc.coordinate(H, ftr, av, tr))
            return {k: np.concatenate([f[k] for f in fs]) for k in fs[0]}
        ytr3 = np.concatenate([Ytr[H]] * len(AUG_Q)); m3 = ytr3 >= 0
        va_av = np.ones((len(va), len(SPECS)), np.float32); fva = sysm.findings(va, H=H, pred=pred_va)
        mv = Yva[H] >= 0; res = {}
        # C2 / C3 (late fusion, no coordination features)
        base = build(("followup",), 6)                                  # C-variants fuse the independent agents' FULL (deep) outputs: logits+avail only
        c2 = M.LRStacker().fit(M.subset(base, m3), ytr3[m3])
        c3 = M.GBMStacker(names=[f"lp_{s}" for s in SPECS] + [f"avail_{s}" for s in SPECS], seed=SEED).fit(M.subset(base, m3), ytr3[m3])
        bundle["meta"][(H, "C2")], bundle["meta"][(H, "C3")] = c2, c3
        # D with follow-up budget sweep
        for b in BUDGETS:
            ff = build(FUNCS, b); d = M.GBMStacker(seed=SEED).fit(M.subset(ff, m3), ytr3[m3]); bundle["meta"][(H, f"D_b{b}")] = d
            fv = Coordinator(budget=b); fv.thr = sysm.thr; fv = fv.coordinate(H, fva, va_av, va)
            res[b] = calibrate.ll(Yva[H][mv], np.clip(d.predict(fv)[mv], 1e-6, 1 - 1e-6))
        bstar = min(res, key=res.get); bundle["choice"][H] = dict(budget=bstar, val_logloss_by_budget=res)
        log("H", H, "follow-up budget val logloss", {k: round(v, 5) for k, v in res.items()}, "-> b*", bstar)
        # D_clean (no availability augmentation) and function ablations at b*
        fc = Coordinator(budget=bstar); fc.thr = sysm.thr; fc1 = fc.coordinate(H, ftr, np.ones((len(tr), len(SPECS)), np.float32), tr)
        m1 = Ytr[H] >= 0
        bundle["meta"][(H, "D_clean")] = M.GBMStacker(seed=SEED).fit(M.subset(fc1, m1), Ytr[H][m1])
        abl = {"no_corroboration": ("corroboration",), "no_contradiction": ("contradiction",), "no_staleness": ("staleness",),
               "no_missing": ("missing",), "no_followup": ("followup",)}
        for nm, drop in abl.items():
            fs = tuple(f for f in FUNCS if f not in drop); ff = build(fs, 0 if "followup" in drop else bstar)
            bundle["meta"][(H, "D_" + nm)] = (M.GBMStacker(seed=SEED).fit(M.subset(ff, m3), ytr3[m3]), fs)
        # E: single agent + same meta family
        ef = SY.single_agent_features(sf_tr, tr, H, thr_all); ef["_thr"] = thr_all
        names = [k for k in ef if not k.startswith("_")]
        bundle["meta"][(H, "E")] = (M.GBMStacker(names=names, seed=SEED).fit({k: v[m1] for k, v in ef.items() if k in names}, Ytr[H][m1]), thr_all)
        if FAMILY != "gru":
            # A_aug: centralised model trained with group-dropout augmentation
            Mtr = A.to_matrix(tr, sysm.cols); mats, ys = [], []
            for k, q in enumerate(AUG_Q):
                av = SY.avail_matrix(tr, q, 100 + k + 1000 * SEED); Xm = SY.mask_columns(tr, av, sysm.groups); mats.append(A.to_matrix(Xm, sysm.cols)); ys.append(Ytr[H])
            Ma, ya = np.vstack(mats), np.concatenate(ys); ma = ya >= 0
            bundle["aug_model"][H] = learners.LGBM(seed=SEED).fit(Ma[ma], ya[ma]); del Ma, mats
            bundle["aug_model"][(H, "plain")] = learners.LGBM(seed=SEED).fit(Mtr[m1], Ytr[H][m1])
        log("H", H, "all metas trained", round(time.time() - t1), "s")
    joblib.dump(bundle, os.path.join(CACHE, PRE + ("arch_bundle_smoke.joblib" if os.environ.get("SMOKE") else ("arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib"))))
    log("saved bundle")

if __name__ == "__main__":
    main()

if FAMILY == "gru" and os.environ.get("GRU_FAIR") == "1":      # convergence / complexity / time record for the fair-budget protocol
    import json
    from research.pharma_mas_forecasting.src.agents import seq_specialist as _SS
    os.makedirs(os.path.join(A.PKG, "results", "grufair"), exist_ok=True)
    json.dump(_SS.FITLOG, open(os.path.join(A.PKG, "results", "grufair", "fitlog_arch_seed" + str(SEED) + ".json"), "w"))
