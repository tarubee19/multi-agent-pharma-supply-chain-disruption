"""Analysis for docs/PREREGISTRATION_COORD_EVIDENCE.md. Usage: ac_analysis.py NAME DIR_MAIN DIR_AC [MARGIN]  (e.g. G1_test multiseed ac | G2_confirm2 g2_confirm2 g2_ac_confirm2 | G2_test g2_retrain g2_ac_test)
Two-way (seed x network) bootstrap B=3000, TOST against the frozen margin, Holm within the primary family (32 cells) and within the secondary family."""
import os, sys, glob, json, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from research.pharma_mas_forecasting.src.evaluation import equivalence as EQ
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); NAME, DM, DA = sys.argv[1:4]; MFILE = sys.argv[4] if len(sys.argv) > 4 else "margin.json"; MARG = json.load(open(os.path.join(PKG, "results", "final", MFILE)))
R = {}
for pat in (f"results/{DM}/seed[0-9].joblib", f"results/{DM}/eaug_seed[0-9].joblib", f"results/{DA}/ac_seed[0-9].joblib"):
    for f in sorted(glob.glob(os.path.join(PKG, pat))): d = joblib.load(f); R.setdefault(d["seed"], {}).update(d["res"])
seeds = [s for s in sorted(R) if all((("rand_q0.00", 7, v) in R[s]) for v in ("D", "A_aug", "E_aug", "AC_full", "AC_logit"))]; S = len(seeds); print(NAME, "seeds", seeds)
SCN = {"rand_q0.00": 100, "rand_q0.25": 75, "rand_q0.50": 50, "rand_q0.75": 25}; Hs = (7, 14, 30, 60); NM = {"C3_gbm": "F", "E_single_agent": "E"}; nm = lambda v: NM.get(v, v)
rng = np.random.default_rng(11); B = 3000
pn = lambda sc, H, v: np.stack([R[s][(sc, H, v)]["ssum"] / np.maximum(R[s][(sc, H, v)]["n"], 1) for s in seeds]); wt = lambda sc, H: R[seeds[0]][(sc, H, "D")]["n"].astype(float)
rows = []
for sc, av in SCN.items():
    for H in Hs:
        for v in ("A", "A_aug", "E_aug", "C3_gbm", "D", "AC_logit", "AC_full"):
            m = {k: np.array([R[s][(sc, H, v)][k] for s in seeds]) for k in ("log_loss", "auroc", "auprc", "brier")}
            rows.append(dict(availability_pct=av, H=H, architecture=nm(v), **{f"{k}_mean": x.mean() for k, x in m.items()}, **{f"{k}_sd": (x.std(ddof=1) if S > 1 else np.nan) for k, x in m.items()}))
T = pd.DataFrame(rows); T.to_csv(os.path.join(PKG, "results", "final", f"ac_{NAME}_consolidated.csv"), index=False)
FAM = {"primary": [("AC_full", "A_aug"), ("AC_full", "D")], "secondary": [("AC_logit", "A_aug"), ("AC_full", "AC_logit"), ("AC_full", "E_aug"), ("D", "A_aug")]}; out = []
for fam, prs in FAM.items():
    for sc, av in SCN.items():
        for H in Hs:
            w = wt(sc, H); delta = MARG[str(H)]["delta_logloss_per_1pp"]
            for a, b in prs:
                diff = pn(sc, H, a) - pn(sc, H, b); N = diff.shape[1]; ps = (diff * w).sum(1) / w.sum(); est = ps.mean(); bt = np.empty(B); si = rng.integers(0, S, (B, S)); ni = rng.integers(0, N, (B, N))
                for i in range(B): d = diff[si[i]].mean(0)[ni[i]]; ww = w[ni[i]]; bt[i] = (d * ww).sum() / ww.sum()
                st = EQ.stats(bt, delta); out.append(dict(family=fam, availability_pct=av, H=H, first=a, second=b, diff=est, seed_sd=ps.std(ddof=1) if S > 1 else np.nan, lo95=st["lo95"], hi95=st["hi95"], lo90=st["lo90"], hi90=st["hi90"], p_zero=st["p_zero"], p_tost=st["p_tost"], p_noninf=st["p_noninf"], delta=delta))
C = pd.DataFrame(out)
for fam in FAM:
    pm = (C.family == fam)
    for col, oc in (("p_zero", "p_zero_holm"), ("p_tost", "p_tost_holm"), ("p_noninf", "p_noninf_holm")): C.loc[pm, oc] = EQ.holm(C.loc[pm, col].to_numpy())
C["verdict"] = [EQ.verdict(r["diff"], r.p_zero_holm, r.p_tost_holm, r.p_noninf_holm, r.delta, r.lo95, r.hi95).replace("D better (superior)", "first better (superior)").replace("D worse (inferior)", "first worse (inferior)") for _, r in C.iterrows()]
C["practically_meaningful"] = ((C.hi95 < -C.delta) | (C.lo95 > C.delta)); C["nominal_sig"] = C.p_zero < .05
C.to_csv(os.path.join(PKG, "results", "final", f"ac_{NAME}_contrasts.csv"), index=False); pd.set_option("display.width", 230)
print(C.groupby(["family", "first", "second", "verdict"]).size().unstack(fill_value=0).to_string())
print(C.groupby(["family", "first", "second"]).agg(nominal=("nominal_sig", "sum"), holm_sig=("p_zero_holm", lambda x: int((x < .05).sum())), practical=("practically_meaningful", "sum"), max_abs=("diff", lambda x: float(np.abs(x).max()))).to_string())
print(C[(C.H == 30) & C.availability_pct.isin([100, 50, 25]) & (C.family == "primary")][["availability_pct", "first", "second", "diff", "lo95", "hi95", "p_zero_holm", "verdict"]].round(5).to_string())
print(T[T.H == 30].pivot(index="availability_pct", columns="architecture", values="log_loss_mean").round(4))
