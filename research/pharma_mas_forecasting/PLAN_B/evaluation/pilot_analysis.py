"""Paired network-bootstrap comparisons on planb_pilot scores (mean over the 2 pilot seeds, mean over the 4 horizons of raw-probability log loss; difference = A - B, NEGATIVE = A better).
Seed variation is NOT resampled (2 seeds): CIs reflect network sampling only and are descriptive. Writes results/pilot/pilot_pairs.csv and pilot_tables.md. No selection happens here."""
import os, sys, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
import numpy as np, pandas as pd, joblib
PB = os.path.join(os.path.dirname(__file__), ".."); RES = os.path.join(PB, "results", "pilot"); sc = joblib.load(os.path.join(RES, "pilot_scores.joblib")); SEEDS = sorted({k[1] for k in sc})
G = {"feed_outage": ["avail100", "avail75", "avail50", "avail25"], "within_feed_degradation": ["deg25", "deg50", "deg75"], "compound_outage(held out)": ["down_external", "down_compliance", "down_internal"]}
models = sorted({k[0] for k in sc}); nn = next(iter(sc.values()))["S"].shape[0]; rng = np.random.default_rng(1); IDX = [rng.integers(0, nn, nn) for _ in range(1000)]; ALL = np.arange(nn)
def L(m, scens, idx): return np.mean([(sc[(m, sd, s)]["S"][idx].sum(0) / sc[(m, sd, s)]["N"][idx].sum(0)).mean() for sd in SEEDS for s in scens])
def LS(m, scens, idx, sd): return np.mean([(sc[(m, sd, s)]["S"][idx].sum(0) / sc[(m, sd, s)]["N"][idx].sum(0)).mean() for s in scens])
def pair(a, b, scens):
    d0 = L(a, scens, ALL) - L(b, scens, ALL); db = np.array([L(a, scens, i) - L(b, scens, i) for i in IDX]); per = [LS(a, scens, ALL, sd) - LS(b, scens, ALL, sd) for sd in SEEDS]
    return d0, np.percentile(db, 2.5), np.percentile(db, 97.5), per
import sys
rows = []
for g, sl in {**G, "clean_complete": ["avail100"], "ALL_scenarios": sum(G.values(), [])}.items():
    for m in models: rows.append(dict(kind="level", group=g, a=m, b="", loss=L(m, sl, ALL)))
PAIRS = [("fixed_individual", b) for b in ("clean", "fixed_common_f50", "fixed_common_f25", "fixed_common_f75", "D_planA", "armM", "A_aug", "E_aug", "A_S_aug", "E_S_aug")] + \
        [("random_individual", b) for b in ("clean", "random_common_R2", "random_common_R1", "random_common_R3", "D_planA", "armM", "A_aug", "E_aug", "A_S_aug", "E_S_aug")] + \
        [("random_individual", "fixed_individual"), ("armM", "D_planA"), ("clean", "D_planA"), ("fixed_common_f50", "clean"), ("A_S_aug", "A_aug"), ("E_S_aug", "E_aug")]
for g, sl in {**G, "clean_complete": ["avail100"], "ALL_scenarios": sum(G.values(), [])}.items():
    for a, b in PAIRS:
        d, lo, hi, per = pair(a, b, sl); rows.append(dict(kind="pair", group=g, a=a, b=b, diff=d, lo=lo, hi=hi, seed_diffs=";".join(f"{x:.5f}" for x in per), same_sign_all_seeds=bool(all(x < 0 for x in per) or all(x > 0 for x in per))))
D = pd.DataFrame(rows); D.to_csv(os.path.join(RES, "pilot_pairs.csv"), index=False)
lv = D[D.kind == "level"].pivot(index="a", columns="group", values="loss")[["clean_complete"] + list(G) + ["ALL_scenarios"]]
# per-scenario table
ps = pd.DataFrame({m: {s: L(m, [s], ALL) for s in sum(G.values(), [])} for m in models}).T
# per-scenario AUROC H30
au = pd.DataFrame({m: {s: np.mean([sc[(m, sd, s)]["auroc30"] for sd in SEEDS]) for s in sum(G.values(), [])} for m in models}).T
pr = D[D.kind == "pair"].copy(); f = lambda r: f"{r['diff']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}]"
md = ["## Mean log loss by scenario group (lower is better; mean over horizons, 2 seeds)\n", "```\n"+lv.round(5).to_string()+"\n```", "\n## Per-scenario log loss\n", "```\n"+ps.round(5).to_string()+"\n```", "\n## Per-scenario AUROC (H30)\n", "```\n"+au.round(4).to_string()+"\n```", "\n## Paired differences A - B (negative = A better), 95% network-bootstrap CI\n"]
for g in list(G) + ["clean_complete", "ALL_scenarios"]:
    t = pr[pr.group == g]; md.append(f"\n### {g}\n"); md.append("```\n" + "\n".join(f"{r['a']:22s} vs {r['b']:18s} {f(r)}  seeds:{r['seed_diffs']}" for _, r in t.iterrows()) + "\n```")
open(os.path.join(RES, "pilot_tables.md"), "w").write("\n".join(md)); print("\n".join(md))
