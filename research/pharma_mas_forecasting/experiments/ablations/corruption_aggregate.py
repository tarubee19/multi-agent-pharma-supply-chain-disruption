"""Aggregate the corruption replication (results/corruption/seed*.joblib): paired damage differences with network-level bootstrap, seed and draw variation,
and superiority / equivalence classification (margin frozen in results/final/margin.json). Contrasts: D - A_aug, D - E_aug (negative = D more robust)."""
import os, glob, json, numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.evaluation import equivalence as EQ
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); margin = json.load(open(os.path.join(PKG, "results", "final", "margin.json")))
files = sorted(glob.glob(os.path.join(PKG, "results", "corruption", "seed[0-9].joblib"))); R = {int(os.path.basename(f)[4]): joblib.load(f) for f in files}; seeds = sorted(R)
print("seeds", seeds); rng = np.random.default_rng(3); B = 2000
conds = sorted({k[1:4] for s in seeds for k in R[s] if k[0] != "meta"}, key=str); allnets = sorted({n for s in seeds for d in range(2) for n in R[s][("meta", d)]["nets"]}); nid = {n: i for i, n in enumerate(allnets)}
def collect(feed_mech_sev, H, a, b):
    """-> per-network mean diff over (seed, draw) [NaN if the network never appeared], per-seed means, per-draw means"""
    S = np.zeros(len(allnets)); C = np.zeros(len(allnets)); per_seed = []; per_draw = {0: [], 1: []}
    for s in seeds:
        sd = []
        for d in range(2):
            key = lambda v: (d,) + feed_mech_sev + (H, v); diff = R[s][key(a)] - R[s][key(b)]; ix = np.array([nid[n] for n in R[s][("meta", d)]["nets"]])
            S[ix] += diff; C[ix] += 1; sd.append(diff.mean()); per_draw[d].append(diff.mean())
        per_seed.append(np.mean(sd))
    return np.where(C > 0, S / np.maximum(C, 1), np.nan), np.array(per_seed), {d: np.mean(v) for d, v in per_draw.items()}
def boot(x):
    x = x[~np.isnan(x)]; ix = rng.integers(0, len(x), (B, len(x))); return x[ix].mean(1), x.mean()
rows = []
for H in (30, 60):
    delta = margin[str(H)]["delta_logloss_per_1pp"]
    for a, b in (("D", "A_aug"), ("D", "E_aug")):
        for c in conds:
            x, ps, pdw = collect(c, H, a, b); bt, mu = boot(x); st = EQ.stats(bt, delta)
            rows.append(dict(H=H, A=a, B=b, feed=c[0], mech=c[1], severity=c[2], diff=mu, seed_sd=ps.std(ddof=1) if len(ps) > 1 else np.nan, draw_gap=abs(pdw[0] - pdw[1]), seeds_neg=int((ps < 0).sum()), n_seeds=len(ps), delta=delta, **st))
        # pooled over all conditions / per mechanism
        for lab, sel in (("ALL", lambda c: True), ("shuffle", lambda c: c[1] == "shuffle"), ("noise", lambda c: c[1] == "noise"), ("stuck", lambda c: c[1] == "stuck")):
            xs = [collect(c, H, a, b) for c in conds if sel(c)]; x = np.nanmean(np.stack([t[0] for t in xs]), 0); ps = np.mean([t[1] for t in xs], 0); bt, mu = boot(x); st = EQ.stats(bt, delta)
            rows.append(dict(H=H, A=a, B=b, feed=lab, mech="pooled", severity=np.nan, diff=mu, seed_sd=ps.std(ddof=1) if len(ps) > 1 else np.nan, draw_gap=np.nan, seeds_neg=int((ps < 0).sum()), n_seeds=len(ps), delta=delta, **st))
D = pd.DataFrame(rows); cell = D.feed.isin(["ALL", "shuffle", "noise", "stuck"]) == False
for (H, a, b), g in D[cell].groupby(["H", "A", "B"]):                 # Holm family: the per-condition contrasts of one horizon x comparator
    D.loc[g.index, "p_zero_holm"] = EQ.holm(g.p_zero.to_numpy()); D.loc[g.index, "p_tost_holm"] = EQ.holm(g.p_tost.to_numpy()); D.loc[g.index, "p_noninf_holm"] = EQ.holm(g.p_noninf.to_numpy())
for i in D.index[~cell]: D.loc[i, ["p_zero_holm", "p_tost_holm", "p_noninf_holm"]] = D.loc[i, ["p_zero", "p_tost", "p_noninf"]].to_numpy()
D["verdict"] = [EQ.verdict(r["diff"], r.p_zero_holm, r.p_tost_holm, r.p_noninf_holm, r.delta, r.lo95, r.hi95) for _, r in D.iterrows()]
D.to_csv(os.path.join(PKG, "results", "final", "corruption_replication.csv"), index=False)
pd.set_option("display.width", 220); print(D[cell].groupby(["H", "B", "verdict"]).size().unstack(fill_value=0)); print(D[~cell][["H", "B", "feed", "diff", "seed_sd", "lo95", "hi95", "verdict"]].round(5).to_string())
