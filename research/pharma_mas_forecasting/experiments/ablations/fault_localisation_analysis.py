"""Analysis of fault-localisation results per pre-specification: pooled/per-mechanism top-1/top-2, paired network bootstrap, Holm over the 2 primary contrasts."""
import os, sys, glob
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "faultloc", "seed?.csv")))]); tim = d[d.method.str.startswith("_timing")]; d = d[~d.method.str.startswith("_timing")]
seeds = sorted(d.seed.unique()); methods = ["D_native", "D_occl", "A_aug_occl", "E_aug_occl", "input_only"]; nets = np.sort(d.net.unique()); ix = {n: i for i, n in enumerate(nets)}
def mat(m, mech=None, col="top1"):   # [seed, net] accuracy (pooled over mechanisms if None)
    x = d[(d.method == m) & ((d.mech == mech) if mech else True)]
    return np.stack([x[x.seed == s].groupby("net")[col].mean().reindex(nets).to_numpy() for s in seeds])
rng = np.random.default_rng(0); B = 2000; idx = rng.integers(0, len(nets), (B, len(nets)))
def boot(v):  # v: per-network value averaged over seeds
    bs = v[idx].mean(1); return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.percentile(bs, 5), np.percentile(bs, 95), bs
rows = []
for mech in (None, "shuffle", "noise", "stuck"):
    for col in ("top1", "top2"):
        for m in methods:
            mu, lo, hi, *_ = boot(np.nanmean(mat(m, mech, col), 0)); rows.append(dict(mech=mech or "pooled", metric=col, method=m, acc=mu, lo=lo, hi=hi))
acc = pd.DataFrame(rows); acc.to_csv(os.path.join(R, "final", "faultloc_accuracy.csv"), index=False)
con = []
pairs = [("D_native", "A_aug_occl", 1), ("D_native", "E_aug_occl", 1), ("D_occl", "A_aug_occl", 0), ("D_occl", "E_aug_occl", 0), ("D_native", "input_only", 0), ("D_occl", "input_only", 0), ("A_aug_occl", "input_only", 0)]
for mech in (None, "shuffle", "noise", "stuck"):
    for col in ("top1", "top2"):
        for a, b, prim in pairs:
            mu, lo, hi, l90, h90, bs = boot(np.nanmean(mat(a, mech, col) - mat(b, mech, col), 0)); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / B)
            con.append(dict(mech=mech or "pooled", metric=col, A=a, B=b, primary=int(prim and mech is None and col == "top1"), diff=mu, lo95=lo, hi95=hi, lo90=l90, hi90=h90, p_nominal=p))
con = pd.DataFrame(con); pr = con.primary == 1; pp = con[pr].p_nominal.to_numpy(); o = np.argsort(pp); adj = np.empty(len(pp)); run = 0
for r, i in enumerate(o): run = max(run, min(1, (len(pp) - r) * pp[i])); adj[i] = run
con["p_holm"] = np.nan; con.loc[pr, "p_holm"] = adj
def verdict(r):
    if r.lo95 > 0: return "A better" + (" (>5pp)" if r["diff"] > .05 else " (<5pp)")
    if r.hi95 < 0: return "A worse" + (" (>5pp)" if r["diff"] < -.05 else " (<5pp)")
    return "equivalent within +-5pp" if (r.lo90 > -.05 and r.hi90 < .05) else "inconclusive"
con["verdict"] = con.apply(verdict, axis=1); con.to_csv(os.path.join(R, "final", "faultloc_contrasts.csv"), index=False)
print(acc[(acc.mech == "pooled")].round(3).to_string()); print(con[con.mech == "pooled"].round(3).to_string()); print(acc[acc.metric == "top1"].pivot(index="method", columns="mech", values="acc").round(3))
t = tim.groupby("method").seconds.agg(["mean", "count"]); print(t)
