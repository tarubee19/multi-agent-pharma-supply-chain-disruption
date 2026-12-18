"""Pre-specified OOD analysis (implements OOD_EXPERIMENT_DESIGN.md section 7). No selection happens here.
  python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/ood_analysis.py      [B=4000 SCORES_GLOB=... OUTDIR=...]
Two-way bootstrap (resample seeds AND the 400 evaluation networks, same resample for every model: paired), percentile 95% CI, bootstrap p-values vs +-delta, Holm within family."""
import os, sys, glob, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("OUTDIR", os.path.join(HERE, "results")); B = int(os.environ.get("B", "4000"))
D_RETRO = float(np.mean([0.0006389224287301064, 0.001354773645547743, 0.0017853319819184942, 0.0031586230704017462])); D_G2 = float(np.mean([0.0012567259207038497, 0.0024767126166732774, 0.005650462396286256, 0.013491283576047654]))
SC = {}; [SC.update(joblib.load(f)) for f in sorted(glob.glob(os.environ.get("SCORES_GLOB", os.path.join(OUT, "ood_scores_seed*.joblib"))))]
SEEDS = sorted({k[1] for k in SC}); MODELS = sorted({k[0] for k in SC}); SCEN = [s for s in T.SCENARIOS if (MODELS[0], SEEDS[0], s) in SC]; ns = len(SEEDS); nn = SC[(MODELS[0], SEEDS[0], SCEN[0])]["S"].shape[0]
S = {m: np.stack([np.stack([SC[(m, sd, k)]["S"] for k in SCEN]) for sd in SEEDS]) for m in MODELS}; N = {m: np.stack([np.stack([SC[(m, sd, k)]["N"] for k in SCEN]) for sd in SEEDS]) for m in MODELS}     # [seed, scen, net, H]
SB = {m: np.stack([np.stack([SC[(m, sd, k)]["Sb"] for k in SCEN]) for sd in SEEDS]) for m in MODELS}
rng = np.random.default_rng(12345); C = np.stack([np.bincount(rng.integers(0, nn, nn), minlength=nn) for _ in range(B)]).astype(float); SI = rng.integers(0, ns, (B, ns))
def cell(m, Cm, num): return (np.einsum("bn,sknh->bskh", Cm, num[m]) / np.einsum("bn,sknh->bskh", Cm, N[m])).mean(-1)                       # [b, seed, scen]
CELL0 = {k: {m: cell(m, np.ones((1, nn)), num)[0] for m in MODELS} for k, num in (("ll", S), ("brier", SB))}; CELLB = {k: {m: cell(m, C, num) for m in MODELS} for k, num in (("ll", S), ("brier", SB))}
def seed0(m, sc, k="ll"): return CELL0[k][m][:, SCEN.index(sc)]
def boot(m, sc, k="ll"): return np.take_along_axis(CELLB[k][m][:, :, SCEN.index(sc)], SI, 1).mean(1)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
def contrast(a, b, sc, k="ll", delta=D_RETRO):
    d0 = seed0(a, sc, k) - seed0(b, sc, k); db = boot(a, sc, k) - boot(b, sc, k); q = lambda x: (np.sum(x) + 1) / (B + 1)
    return dict(a=a, b=b, scenario=sc, mechanism=T.MECH.get(sc, "clean"), metric=k, diff=float(d0.mean()), lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)), seed_diffs=";".join(f"{x:+.5f}" for x in d0),
                n_seeds_same_sign=int(max((d0 < 0).sum(), (d0 > 0).sum())), p_sup=q(db >= -delta), p_inf=q(db <= delta), p_eq=max(q(db >= delta), q(db <= -delta)))
def classify(rows):
    d = pd.DataFrame(rows)
    for c in ("p_sup", "p_inf", "p_eq"): d[c + "_holm"] = holm(d[c].to_numpy())
    d["class"] = np.where(d.p_sup_holm < .05, "SUPERIOR", np.where(d.p_eq_holm < .05, "equivalent", np.where(d.p_inf_holm < .05, "INFERIOR", "inconclusive")))
    return d
def run_family(pairs, scens, delta):
    rows = [contrast(a, b, s, delta=delta) for s in scens for a, b in pairs]; return classify(rows)
PAIRS = [("random_individual", "clean"), ("random_individual", "A_S_aug"), ("random_individual", "E_S_aug"), ("A_S_aug", "A_aug"), ("E_S_aug", "E_aug")]       # P1 masking benefit of the team, P2/P3 team vs matched centralised, P4/P5 masking benefit of centralised
HEAD = list(T.HEADLINE.values()); out = {}
for tag, delta in (("retro_delta_0.00173", D_RETRO), ("g2_delta_0.0057", D_G2)):
    prim = run_family(PAIRS, HEAD, delta); prim.insert(0, "family", "PRIMARY (Holm over 20)"); prim["delta"] = delta
    other = [s for s in SCEN if s not in HEAD and s != "clean"]; sec = run_family(PAIRS, other, delta); sec.insert(0, "family", "SECONDARY other severities (Holm over %d)" % (len(other) * 5)); sec["delta"] = delta
    clean = run_family(PAIRS, ["clean"], delta); clean.insert(0, "family", "REFERENCE clean input (Holm over 5)"); clean["delta"] = delta
    fx = classify([contrast("fixed_individual", b, s, delta=delta) for s in HEAD + ["clean"] for b in ("clean", "A_S_aug", "E_S_aug", "random_individual")]); fx.insert(0, "family", "SECONDARY S-fixed (Holm over %d)" % (5 * 4)); fx["delta"] = delta
    out[tag] = pd.concat([prim, sec, clean, fx]); out[tag].to_csv(os.path.join(OUT, f"ood_contrasts_{tag}.csv"), index=False)
def flags(df, mech):
    g = lambda a, b: df[(df.a == a) & (df.b == b) & (df.scenario == T.HEADLINE[mech]) & (df.family.str.startswith("PRIMARY"))].iloc[0]
    mk, dA, dE, cA, cE = g("random_individual", "clean"), g("random_individual", "A_S_aug"), g("random_individual", "E_S_aug"), g("A_S_aug", "A_aug"), g("E_S_aug", "E_aug"); dl = mk.delta
    A_ = mk.hi < -dl; mult = dA["class"] == "SUPERIOR" and dE["class"] == "SUPERIOR"; Cc = dA["class"] != "SUPERIOR" and dE["class"] != "SUPERIOR"; cen = (cA.hi < -dl) or (cE.hi < -dl)
    D_ = (not A_) and (not cen)
    return dict(mechanism=mech, headline=T.HEADLINE[mech], team_masking_helps_A=bool(A_), team_beats_both_matched=bool(mult), matched_centralised_not_beaten_C=bool(Cc), centralised_masking_helps=bool(cen), neither_generalises_D=bool(D_), B_masking_not_beyond_training=bool(not A_))
fl = {tag: pd.DataFrame([flags(df, m) for m in T.HEADLINE]) for tag, df in out.items()}
# ---------------- model summary (log loss per seed, mean, AUROC/ECE/Brier/calibration) ----------------
rows = []
for m in MODELS:
    for sc in SCEN:
        ll = CELL0["ll"][m][:, SCEN.index(sc)]; br = CELL0["brier"][m][:, SCEN.index(sc)]
        rows.append(dict(model=m, scenario=sc, mechanism=T.MECH.get(sc, "clean"), logloss=ll.mean(), logloss_seed_sd=ll.std(ddof=1) if ns > 1 else np.nan, per_seed=";".join(f"{x:.5f}" for x in ll), brier=br.mean(),
                         auroc_H30=np.mean([SC[(m, sd, sc)]["auroc"][30] for sd in SEEDS]), auroc_H7=np.mean([SC[(m, sd, sc)]["auroc"][7] for sd in SEEDS]), auroc_H60=np.mean([SC[(m, sd, sc)]["auroc"][60] for sd in SEEDS]),
                         ece_H30=np.mean([SC[(m, sd, sc)]["ece"][30] for sd in SEEDS]), cal_slope_H30=np.mean([SC[(m, sd, sc)]["cal_slope30"] for sd in SEEDS]), cal_intercept_H30=np.mean([SC[(m, sd, sc)]["cal_int30"] for sd in SEEDS])))
summ = pd.DataFrame(rows); summ.to_csv(os.path.join(OUT, "ood_model_summary.csv"), index=False)
brier_c = classify([contrast(a, b, s, k="brier", delta=1e-9) for s in HEAD for a, b in PAIRS]); brier_c = brier_c[["a", "b", "scenario", "diff", "lo", "hi", "seed_diffs"]]; brier_c.to_csv(os.path.join(OUT, "ood_brier_contrasts.csv"), index=False)
# ---------------- markdown ----------------
f = lambda x: f"{x:+.5f}"; md = [f"# OOD tables (auto-generated). seeds {SEEDS}, {nn} networks, B={B}, delta_retro={D_RETRO:.5f} (retrospective, from Plan A G1), delta_G2={D_G2:.5f}\n"]
piv = summ.pivot(index="scenario", columns="model", values="logloss").loc[SCEN]; md += ["## Mean log loss (mean over seeds)\n", "```", piv.round(5).to_string(), "```\n"]
sd_ = summ.pivot(index="scenario", columns="model", values="logloss_seed_sd").loc[SCEN]; md += ["## Between-seed SD of log loss\n", "```", sd_.round(5).to_string(), "```\n"]
for k, ttl in (("auroc_H30", "AUROC H30"), ("ece_H30", "ECE H30 (10 bins)"), ("brier", "Brier score (mean over horizons)"), ("cal_slope_H30", "Calibration slope H30 (logit recalibration; 1 = calibrated)"), ("cal_intercept_H30", "Calibration intercept H30 (0 = calibrated)")):
    md += [f"## {ttl}\n", "```", summ.pivot(index="scenario", columns="model", values=k).loc[SCEN].round(4).to_string(), "```\n"]
for tag, df in out.items():
    md.append(f"## Contrasts, delta = {tag}\n")
    for fam, g in df.groupby("family", sort=False):
        md += [f"### {fam}\n", "```"] + [f"{r.scenario:14s} {r.a:18s} - {r.b:18s} {f(r['diff'])} [{f(r.lo)},{f(r.hi)}] seeds {r.seed_diffs} | Holm p_sup={r.p_sup_holm:.3f} p_eq={r.p_eq_holm:.3f} p_inf={r.p_inf_holm:.3f} -> {r['class']}" + (" (detectable but negligible)" if (r.lo > 0 and r.hi < r.delta) or (r.hi < 0 and r.lo > -r.delta) else "") for _, r in g.iterrows()] + ["```\n"]
    md += [f"### Interpretation flags (headline severities), delta = {tag}\n", "```", fl[tag].to_string(index=False), "```\n"]
md += ["## Brier contrasts at headline severity (descriptive, no delta)\n", "```", brier_c.round(6).to_string(index=False), "```\n"]
open(os.path.join(OUT, "ood_tables.md"), "w").write("\n".join(md)); pd.concat(fl, names=["delta"]).to_csv(os.path.join(OUT, "ood_flags.csv")); print("\n".join(md[-16:])[:3000])
