"""Analysis for docs/PREREGISTRATION_FAULT_LOCALISATION_2.md."""
import os, glob
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(__file__), "..", "..", "results"); F = ["weather", "logistics", "operations", "regulatory", "financial", "network"]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "faultloc", "v2_seed?.csv")))], ignore_index=True); tim = d[d.method.str.startswith("_timing")]; d = d[~d.method.str.startswith("_timing")].copy()
seeds = sorted(d.seed.unique()); nets = np.sort(d.net.unique())
# consistency with the first run: identical ground truth and (deterministic) identical top-1 for the shared methods
old = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, "faultloc", "seed?.csv")))]); old = old[~old.method.str.startswith("_timing")]
chk = old[old.method == "input_only"][["seed", "mech", "net", "truth"]].merge(d[d.method == "input_only"][["seed", "mech", "net", "truth"]], on=["seed", "mech", "net"], suffixes=("_old", "_new"))
print("ground truth identical to first run:", bool((chk.truth_old == chk.truth_new).all()), len(chk))
o = old.set_index(["seed", "mech", "method", "net"]).top1; n_ = d.set_index(["seed", "mech", "method", "net"]).top1
ren = {"D_native": "D_disagree"}; diffs = []
for om, nm in [("D_native", "D_disagree"), ("A_aug_occl", "A_aug_occl"), ("E_aug_occl", "E_aug_occl"), ("D_occl", "D_occl"), ("input_only", "input_only")]:
    a = old[old.method == om].set_index(["seed", "mech", "net"]).top1; b = d[d.method == nm].set_index(["seed", "mech", "net"]).top1; diffs.append((om, float((a - b.reindex(a.index)).abs().max())))
print("max |top1 old - new| per reproduced method:", diffs)
methods = sorted(d.method.unique()); rng = np.random.default_rng(0); B = 2000; idx = rng.integers(0, len(nets), (B, len(nets)))
def mat(m, mech=None, col="top1"):
    x = d[(d.method == m) & ((d.mech == mech) if mech else True)]; return np.stack([x[x.seed == s].groupby("net")[col].mean().reindex(nets).to_numpy() for s in seeds])
def boot(v): bs = v[idx].mean(1); return v.mean(), *np.percentile(bs, [2.5, 97.5, 5, 95]), bs
rows = []
for mech in (None, "shuffle", "noise", "stuck"):
    for col in ("top1", "top2"):
        for m in methods: mu, lo, hi, *_ = boot(np.nanmean(mat(m, mech, col), 0)); rows.append(dict(mech=mech or "pooled", metric=col, method=m, acc=mu, lo=lo, hi=hi))
acc = pd.DataFrame(rows); acc.to_csv(os.path.join(R, "final", "faultloc2_accuracy.csv"), index=False)
piv = acc[acc.metric == "top1"].pivot(index="method", columns="mech", values="acc")[["pooled", "shuffle", "noise", "stuck"]].round(3); print(piv)
pool = acc[(acc.mech == "pooled") & (acc.metric == "top1")].set_index("method").acc
bestA = max(["A_aug_shap_abs", "A_aug_shap_dis"], key=lambda k: pool[k]); bestE = max(["E_aug_shap_abs", "E_aug_shap_dis"], key=lambda k: pool[k]); print("best centralised native variants:", bestA, bestE)
pairs = [("D_disagree", bestA, 1), ("D_disagree", bestE, 1), ("D_disagree", "D_own", 0), ("D_disagree", "D_occl", 0), ("D_disagree", "input_only", 0), (bestA, "A_aug_occl", 0), (bestE, "E_aug_occl", 0), ("D_disagree", "A_aug_shap_abs", 0), ("D_disagree", "A_aug_shap_dis", 0), ("D_disagree", "E_aug_shap_abs", 0), ("D_disagree", "E_aug_shap_dis", 0)]
con = []
for mech in (None, "shuffle", "noise", "stuck"):
    for col in ("top1", "top2"):
        for a, b, prim in pairs:
            mu, lo, hi, l90, h90, bs = boot(np.nanmean(mat(a, mech, col) - mat(b, mech, col), 0)); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / B)
            con.append(dict(mech=mech or "pooled", metric=col, first=a, second=b, primary=int(prim and mech is None and col == "top1"), diff=mu, lo95=lo, hi95=hi, lo90=l90, hi90=h90, p_nominal=p))
con = pd.DataFrame(con); pr = con.primary == 1; pp = con[pr].p_nominal.to_numpy(); oo = np.argsort(pp); adj = np.empty(len(pp)); run = 0
for r, i in enumerate(oo): run = max(run, min(1, (len(pp) - r) * pp[i])); adj[i] = run
con["p_holm"] = np.nan; con.loc[pr, "p_holm"] = adj
def verdict(r):
    if r.lo95 > 0: return "first better" + (" (>5pp)" if r["diff"] > .05 else " (<5pp)")
    if r.hi95 < 0: return "first worse" + (" (>5pp)" if r["diff"] < -.05 else " (<5pp)")
    return "equivalent within +-5pp" if (r.lo90 > -.05 and r.hi90 < .05) else "inconclusive"
con["verdict"] = con.apply(verdict, axis=1); con.to_csv(os.path.join(R, "final", "faultloc2_contrasts.csv"), index=False)
print(con[(con.mech == "pooled") & (con.metric == "top1")].round(3).to_string())
print(con[(con.metric == "top1") & (con.mech != "pooled") & con["first"].eq("D_disagree") & con.second.isin([bestA, bestE, "D_own"])][["mech", "second", "diff", "lo95", "hi95", "verdict"]].round(3).to_string())
# per-feed recall and confusion matrices (pooled over seeds and mechanisms; rows = true feed, cols = predicted)
key = ["D_disagree", "D_own", bestA, bestE, "A_aug_occl", "E_aug_occl", "D_occl", "input_only"]; rec = []; cms = {}
for m in key:
    x = d[d.method == m]
    for mech in (None, "shuffle", "noise", "stuck"):
        y = x if mech is None else x[x.mech == mech]
        for j in range(6): yy = y[y.truth == j]; rec.append(dict(method=m, mech=mech or "pooled", feed=F[j], n=len(yy), recall=float((yy.pred == j).mean())))
    cm = pd.crosstab(x.truth, x.pred).reindex(index=range(6), columns=range(6), fill_value=0); cms[m] = cm
rec = pd.DataFrame(rec); rec.to_csv(os.path.join(R, "final", "faultloc2_per_feed_recall.csv"), index=False); print(rec[rec.mech == "pooled"].pivot(index="method", columns="feed", values="recall")[F].round(2))
with open(os.path.join(R, "final", "faultloc2_confusion.md"), "w") as f:
    f.write("# Confusion matrices (rows = injected feed, columns = predicted feed; pooled over 3 seeds and 3 mechanisms; counts)\n\n")
    for m, cm in cms.items(): cm.index = [x for x in F]; cm.columns = F; f.write(f"## {m}\n\n```\n" + cm.to_string() + "\n```\n\n")
t = tim.groupby("method").agg(sec=("seconds", "mean"), rows=("nrows", "mean")); t["sec_per_1000_rows"] = 1000 * t.sec / t.rows; t.to_csv(os.path.join(R, "final", "faultloc2_latency.csv")); print(t.round(4))
