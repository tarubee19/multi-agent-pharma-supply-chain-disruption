"""Aggregate multi-seed results (test split only). Two sources of uncertainty are separated:
 - seed SD  : std over training seeds of the network-pooled mean log loss (or paired difference)
 - network CI: paired cluster bootstrap over test networks (seed-averaged per-network losses)
 - two-way  : resample networks AND seeds jointly (conservative total uncertainty).
Effect size: mean paired diff / SD of per-network paired diffs (Cohen's d_z), plus diff/seed-SD."""
import os, glob, sys, itertools
import numpy as np, pandas as pd, joblib
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
R = {}
for f in sorted(glob.glob(os.path.join(PKG, "results", "multiseed", "seed*.joblib"))):
    if os.path.basename(f).startswith("eaug_"): continue
    d = joblib.load(f); R[d["seed"]] = d["res"]
for f in sorted(glob.glob(os.path.join(PKG, "results", "multiseed", "eaug_seed*.joblib"))):   # failure-trained single agent, same scenarios
    d = joblib.load(f)
    if d["seed"] in R: R[d["seed"]].update(d["res"])
R = {s_: r for s_, r in R.items() if all(k in r for k in [(sc, 30, "E_aug") for sc in ("rand_q0.50",)]) } if os.environ.get("REQUIRE_EAUG") else R
seeds = sorted(R); S = len(seeds); print("seeds", seeds)
keys = list(R[seeds[0]]); scen = sorted({k[0] for k in keys}); Hs = sorted({k[1] for k in keys}); var = sorted({k[2] for k in keys})
def per_net(sc, H, v):   # seeds x networks mean loss
    return np.stack([R[s][(sc, H, v)]["ssum"] / np.maximum(R[s][(sc, H, v)]["n"], 1) for s in seeds])
def wts(sc, H, v): return R[seeds[0]][(sc, H, v)]["n"].astype(float)
rng = np.random.default_rng(0); B = 2000
def pooled(m, w): return (m * w).sum(-1) / w.sum()
PAIRS = [("D", "A"), ("D", "A_aug"), ("D", "C3_gbm"), ("D", "E_single_agent"), ("A_aug", "A"), ("D", "C1_mean"), ("C3_gbm", "A_aug"), ("E_single_agent", "A"), ("D", "E_aug"), ("A_aug", "E_aug"), ("E_aug", "E_single_agent"), ("C3_gbm", "E_aug"), ("E_aug", "A")]
rows = []
for sc in scen:
    for H in Hs:
        for a, b in PAIRS:
            if (sc, H, a) not in R[seeds[0]] or (sc, H, b) not in R[seeds[0]]: continue
            w = wts(sc, H, a); ma, mb = per_net(sc, H, a), per_net(sc, H, b); diff = ma - mb
            per_seed = pooled(diff, w); nets = diff.mean(0); N = len(nets)
            est = per_seed.mean(); seed_sd = per_seed.std(ddof=1) if S > 1 else np.nan
            # network-only bootstrap on seed-averaged diffs
            idx = rng.integers(0, N, (B, N)); bnet = (nets[idx] * w[idx]).sum(1) / w[idx].sum(1)
            # two-way bootstrap: seeds and networks
            sidx = rng.integers(0, S, (B, S)); bt = np.empty(B)
            for i in range(B):
                d = diff[sidx[i]].mean(0); j = idx[i]; bt[i] = (d[j] * w[j]).sum() / w[j].sum()
            dz = est / (np.sqrt(np.cov(nets, aweights=w)) + 1e-12) if N > 1 else np.nan
            rows.append(dict(scenario=sc, H=H, A=a, B=b, diff=est, seed_sd=seed_sd, net_lo=np.percentile(bnet, 2.5), net_hi=np.percentile(bnet, 97.5),
                             two_lo=np.percentile(bt, 2.5), two_hi=np.percentile(bt, 97.5), d_z=dz, n_seeds_negative=int((per_seed < 0).sum()), n_seeds=S))
pd.DataFrame(rows).to_csv(os.path.join(PKG, "results", "multiseed", "paired_multiseed.csv"), index=False)
# absolute metrics: mean +- SD over seeds
ab = []
for sc in scen:
    for H in Hs:
        for v in var:
            if (sc, H, v) not in R[seeds[0]]: continue
            r = {m: np.array([R[s][(sc, H, v)][m] for s in seeds]) for m in ("log_loss", "brier", "auroc", "auprc")}
            ab.append(dict(scenario=sc, H=H, variant=v, **{f"{m}_mean": x.mean() for m, x in r.items()}, **{f"{m}_sd": (x.std(ddof=1) if S > 1 else np.nan) for m, x in r.items()}))
pd.DataFrame(ab).to_csv(os.path.join(PKG, "results", "multiseed", "abs_multiseed.csv"), index=False)
print(pd.DataFrame(rows).query("scenario in ['rand_q0.50'] and A=='D'").round(5).to_string())
