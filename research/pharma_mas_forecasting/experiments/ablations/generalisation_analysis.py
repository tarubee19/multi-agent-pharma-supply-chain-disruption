"""Phase 4 analysis of the additional environments / model family. For each results directory (g2_frozen, g2_retrain, gru) with the same scenario grid
(random persistent failures, availability 100/75/50/25%): consolidated mean +- seed-SD table and paired contrasts (two-way seed x network bootstrap, TOST against the FROZEN
G1-validation margin, Holm within the primary family D-A_aug, D-E_aug).
    python .../generalisation_analysis.py g2_frozen
"""
import os, sys, glob, json, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from research.pharma_mas_forecasting.src.evaluation import equivalence as EQ
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); DIR = sys.argv[1]; MARG = json.load(open(os.path.join(PKG, "results", "final", "margin.json")))
R = {}
for f in sorted(glob.glob(os.path.join(PKG, "results", DIR, "seed[0-9].joblib"))): d = joblib.load(f); R[d["seed"]] = d["res"]
for f in sorted(glob.glob(os.path.join(PKG, "results", DIR, "eaug_seed[0-9].joblib"))): d = joblib.load(f); R.setdefault(d["seed"], {}).update(d["res"])
seeds = [s for s in sorted(R) if ("rand_q0.00", 7, "E_aug") in R[s] and ("rand_q0.00", 7, "D") in R[s]]; S = len(seeds); print(DIR, "seeds", seeds)
NAME = {"A": "A", "A_aug": "A_aug", "C1_mean": "C1", "C3_gbm": "F", "D": "D", "E_single_agent": "E", "E_aug": "E_aug"}; SCN = {"rand_q0.00": 100, "rand_q0.25": 75, "rand_q0.50": 50, "rand_q0.75": 25}; Hs = (7, 14, 30, 60)
rng = np.random.default_rng(5); B = 3000
pn = lambda sc, H, v: np.stack([R[s][(sc, H, v)]["ssum"] / np.maximum(R[s][(sc, H, v)]["n"], 1) for s in seeds]); wt = lambda sc, H: R[seeds[0]][(sc, H, "D")]["n"].astype(float)
rows = []
for sc, av in SCN.items():
    for H in Hs:
        for v, nm in NAME.items():
            m = {k: np.array([R[s][(sc, H, v)][k] for s in seeds]) for k in ("log_loss", "auroc", "auprc")}
            rows.append(dict(availability_pct=av, H=H, architecture=nm, **{f"{k}_mean": x.mean() for k, x in m.items()}, **{f"{k}_sd": (x.std(ddof=1) if S > 1 else np.nan) for k, x in m.items()}))
T = pd.DataFrame(rows); T.to_csv(os.path.join(PKG, "results", "final", f"{DIR}_consolidated.csv"), index=False)
PRIM = [("D", "A_aug"), ("D", "E_aug")]; REF = [("D", "A"), ("D", "E_single_agent"), ("A_aug", "A"), ("E_aug", "E_single_agent"), ("A_aug", "E_aug"), ("D", "C3_gbm")]; out = []
for fam, prs in (("primary", PRIM), ("reference", REF)):
    for sc, av in SCN.items():
        for H in Hs:
            w = wt(sc, H); delta = MARG[str(H)]["delta_logloss_per_1pp"]
            for a, b in prs:
                diff = pn(sc, H, a) - pn(sc, H, b); N = diff.shape[1]; ps = (diff * w).sum(1) / w.sum(); est = ps.mean(); bt = np.empty(B); si = rng.integers(0, S, (B, S)); ni = rng.integers(0, N, (B, N))
                for i in range(B): d = diff[si[i]].mean(0)[ni[i]]; ww = w[ni[i]]; bt[i] = (d * ww).sum() / ww.sum()
                st = EQ.stats(bt, delta); out.append(dict(family=fam, availability_pct=av, H=H, A=NAME[a], B=NAME[b], diff=est, seed_sd=ps.std(ddof=1) if S > 1 else np.nan, lo=st["lo95"], hi=st["hi95"], lo90=st["lo90"], hi90=st["hi90"], p_zero=st["p_zero"], p_tost=st["p_tost"], p_noninf=st["p_noninf"], seeds_neg=int((ps < 0).sum()), delta=delta))
C = pd.DataFrame(out); pm = C.family == "primary"
for col, oc in (("p_zero", "p_zero_holm"), ("p_tost", "p_tost_holm"), ("p_noninf", "p_noninf_holm")): C.loc[pm, oc] = EQ.holm(C.loc[pm, col].to_numpy())
C["verdict"] = [EQ.verdict(r["diff"], r.p_zero_holm, r.p_tost_holm, r.p_noninf_holm, r.delta, r.lo, r.hi) if r.family == "primary" else "" for _, r in C.iterrows()]
C.to_csv(os.path.join(PKG, "results", "final", f"{DIR}_contrasts.csv"), index=False); pd.set_option("display.width", 220)
print(C[pm].groupby(["B", "verdict"]).size().unstack(fill_value=0)); print(C[pm & (C.H == 30)][["availability_pct", "B", "diff", "lo", "hi", "verdict"]].round(5).to_string())
print(C[(~pm) & (C.H == 30) & C.availability_pct.isin([100, 50])][["availability_pct", "A", "B", "diff", "lo", "hi"]].round(5).to_string())
print(T[(T.H == 30)].pivot(index="availability_pct", columns="architecture", values="log_loss_mean").round(4))
