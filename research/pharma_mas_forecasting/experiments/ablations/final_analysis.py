"""Final consolidated analysis (test split, 5 seeds; holdout untouched).
Variants: A clean-trained centralised, A_aug failure-trained centralised, C1 (mean fusion), F=C3 (missingness-aware learned fusion), D coordinated,
E clean-trained single agent, E_aug failure-trained single agent. Scenarios: random persistent failures, availability 100/75/50/25% (q=0/.25/.5/.75).
PRIMARY FAMILY (the central question): D - A_aug and D - E_aug, 4 availabilities x 4 horizons = 32 contrasts; two-way (seed x network) bootstrap, Holm over the family.
Equivalence margin (declared here, exploratory): delta = 0.5% of the cell's A_aug log loss; 'equivalent' if the 95% two-way CI lies inside (-delta,+delta).
Reference contrasts (not Holm-corrected, reported for context): D-A, D-E, A_aug-A, E_aug-E, A_aug-E_aug, D-F."""
import os, glob, numpy as np, pandas as pd, joblib
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
R = {}
for f in sorted(glob.glob(os.path.join(PKG, "results", "multiseed", "seed*.joblib"))): d = joblib.load(f); R[d["seed"]] = d["res"]
for f in sorted(glob.glob(os.path.join(PKG, "results", "multiseed", "eaug_seed*.joblib"))): d = joblib.load(f); R[d["seed"]].update(d["res"])
seeds = sorted(R); S = len(seeds); assert S == 5 and all((("rand_q0.00", 7, "E_aug") in R[s]) for s in seeds)
NAME = {"A": "A", "A_aug": "A_aug", "C1_mean": "C1", "C3_gbm": "F", "D": "D", "E_single_agent": "E", "E_aug": "E_aug"}
SCN = {"rand_q0.00": 100, "rand_q0.25": 75, "rand_q0.50": 50, "rand_q0.75": 25}; Hs = (7, 14, 30, 60); B = 4000; rng = np.random.default_rng(1)
def pn(sc, H, v): return np.stack([R[s][(sc, H, v)]["ssum"] / np.maximum(R[s][(sc, H, v)]["n"], 1) for s in seeds])
def wt(sc, H): return R[seeds[0]][(sc, H, "D")]["n"].astype(float)
# ---- consolidated absolute table
rows = []
for sc, av in SCN.items():
    for H in Hs:
        for v, nm in NAME.items():
            m = {k: np.array([R[s][(sc, H, v)][k] for s in seeds]) for k in ("log_loss", "brier", "auroc", "auprc")}
            rows.append(dict(availability_pct=av, H=H, architecture=nm, **{f"{k}_mean": x.mean() for k, x in m.items()}, **{f"{k}_sd": x.std(ddof=1) for k, x in m.items()}))
T = pd.DataFrame(rows); T.to_csv(os.path.join(PKG, "results", "final", "consolidated_results.csv"), index=False)
# ---- paired contrasts
PRIM = [("D", "A_aug"), ("D", "E_aug")]; REF = [("D", "A"), ("D", "E_single_agent"), ("A_aug", "A"), ("E_aug", "E_single_agent"), ("A_aug", "E_aug"), ("D", "C3_gbm")]
out = []
for fam, prs in (("primary", PRIM), ("reference", REF)):
    for sc, av in SCN.items():
        for H in Hs:
            w = wt(sc, H); base = np.mean([R[s][(sc, H, "A_aug")]["log_loss"] for s in seeds]); delta = 0.005 * base
            for a, b in prs:
                diff = pn(sc, H, a) - pn(sc, H, b); N = diff.shape[1]; ps = (diff * w).sum(1) / w.sum(); est = ps.mean(); sd_s = ps.std(ddof=1)
                si = rng.integers(0, S, (B, S)); ni = rng.integers(0, N, (B, N)); bt = np.empty(B)
                for i in range(B):
                    d = diff[si[i]].mean(0)[ni[i]]; ww = w[ni[i]]; bt[i] = (d * ww).sum() / ww.sum()
                lo, hi = np.percentile(bt, [2.5, 97.5]); p = max(2 * min((bt <= 0).mean(), (bt >= 0).mean()), 1 / B)
                nets = diff.mean(0); dz = est / np.sqrt(np.cov(nets, aweights=w))
                out.append(dict(family=fam, availability_pct=av, H=H, A=NAME[a], B=NAME[b], diff=est, seed_sd=sd_s, lo=lo, hi=hi, p_two_way=min(p, 1), d_z=dz, seeds_neg=int((ps < 0).sum()),
                                delta=delta, equivalent=bool(lo > -delta and hi < delta)))
C = pd.DataFrame(out)
pm = C.family == "primary"; ps_ = C.loc[pm, "p_two_way"].to_numpy(); o = np.argsort(ps_); m = len(ps_); adj = np.empty(m); run = 0
for r, i in enumerate(o): run = max(run, (m - r) * ps_[i]); adj[i] = min(run, 1)
C.loc[pm, "p_holm"] = adj
def verdict(r):
    if r.family != "primary": return ""
    if r.p_holm < .05: return "D better" if r["diff"] < 0 else "D worse"
    return "equivalent (within 0.5%)" if r.equivalent else "inconclusive"
C["verdict"] = C.apply(verdict, axis=1); C.to_csv(os.path.join(PKG, "results", "final", "paired_contrasts.csv"), index=False)
P = C[pm]; print(P.groupby(["B", "verdict"]).size().unstack(fill_value=0)); print(P[P.verdict.isin(["D better", "D worse"])][["availability_pct", "H", "B", "diff", "lo", "hi", "p_holm", "d_z"]].round(5).to_string())
print("max |D-A_aug|, |D-E_aug| =", P["diff"].abs().groupby(P.B).max().round(5).to_dict())
# ---- markdown table: log loss mean +- seed SD
L = ["| Avail. | H | " + " | ".join(NAME.values()) + " |", "|---|---|" + "---|" * len(NAME)]
for av in (100, 75, 50, 25):
    for H in Hs:
        r = T[(T.availability_pct == av) & (T.H == H)].set_index("architecture"); best = r.log_loss_mean.min()
        L.append(f"| {av}% | {H} | " + " | ".join((f"**{r.loc[n].log_loss_mean:.4f}**" if abs(r.loc[n].log_loss_mean - best) < 5e-5 else f"{r.loc[n].log_loss_mean:.4f}") + f" ±{r.loc[n].log_loss_sd:.4f}" for n in NAME.values()) + " |")
open(os.path.join(PKG, "results", "final", "consolidated_table.md"), "w").write("Test split, mean ± SD over 5 training seeds of log loss (lower is better). Bold = within 0.00005 of the cell minimum.\n\n" + "\n".join(L) + "\n")
print("\n".join(L[:8]))
