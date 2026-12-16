"""Implements CONFIRMATION_PROTOCOL.md section 5 exactly (two-way seed x network bootstrap, Holm, practical margin, outcome rule). No selection happens here.
    python PLAN_B/evaluation/confirmation_analysis.py  [SCORES_GLOB=...  B=4000]"""
import os, sys, glob, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4)))
import numpy as np, pandas as pd, joblib
PB = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); OUT = os.environ.get("OUTDIR", os.path.join(PB, "results", "confirmation"))
B = int(os.environ.get("B", "4000")); DELTA = float(np.mean([0.0006389224287301064, 0.001354773645547743, 0.0017853319819184942, 0.0031586230704017462])); DELTA_G2 = float(np.mean([0.0012567259207038497, 0.0024767126166732774, 0.005650462396286256, 0.013491283576047654]))
SC = {}; [SC.update(joblib.load(f)) for f in sorted(glob.glob(os.environ.get("SCORES_GLOB", os.path.join(OUT, "confirm_scores_seeds*.joblib"))))]
SEEDS = sorted({k[1] for k in SC}); MODELS = sorted({k[0] for k in SC}); SCEN = ["avail100", "avail75", "avail50", "avail25", "deg25", "deg50", "deg75", "down_external", "down_compliance", "down_internal"]
GROUPS = {"ALL": SCEN, "feed_outage": SCEN[:4], "within_feed_degradation": SCEN[4:7], "compound(held out)": SCEN[7:]}; ns, nn = len(SEEDS), next(iter(SC.values()))["S"].shape[0]
S = {m: np.stack([np.stack([SC[(m, sd, k)]["S"] for k in SCEN]) for sd in SEEDS]) for m in MODELS}; N = {m: np.stack([np.stack([SC[(m, sd, k)]["N"] for k in SCEN]) for sd in SEEDS]) for m in MODELS}     # [seed, scen, net, H]
rng = np.random.default_rng(12345); C = np.stack([np.bincount(rng.integers(0, nn, nn), minlength=nn) for _ in range(B)]).astype(float); SI = rng.integers(0, ns, (B, ns))
def Lcell(m, Cm):                                     # [b, seed, scen] mean-over-horizon log loss for network weights Cm [b, nn]
    return (np.einsum("bn,sknh->bskh", Cm, S[m]) / np.einsum("bn,sknh->bskh", Cm, N[m])).mean(-1)
CELL0 = {m: Lcell(m, np.ones((1, nn))) [0] for m in MODELS}; CELLB = {m: Lcell(m, C) for m in MODELS}
def grp_seed0(m, g): return CELL0[m][:, [SCEN.index(k) for k in GROUPS[g]]].mean(1)                                      # [seed]
def grp_boot(m, g): G = CELLB[m][:, :, [SCEN.index(k) for k in GROUPS[g]]].mean(2); return np.take_along_axis(G, SI, 1).mean(1)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
def contrast(a, b, g):
    d0 = grp_seed0(a, g) - grp_seed0(b, g); db = grp_boot(a, g) - grp_boot(b, g); q = lambda x: (np.sum(x) + 1) / (B + 1)
    return dict(a=a, b=b, group=g, diff=float(d0.mean()), lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)), seed_diffs=";".join(f"{x:+.5f}" for x in d0), n_seeds_same_sign=int(max((d0 < 0).sum(), (d0 > 0).sum())),
                p_sup=q(db >= -DELTA), p_inf=q(db <= DELTA), p_eq=max(q(db >= DELTA), q(db <= -DELTA)))
def classify(rows, delta_note=""):
    pd_ = pd.DataFrame(rows)
    for c in ("p_sup", "p_inf", "p_eq"): pd_[c + "_holm"] = holm(pd_[c].to_numpy())
    pd_["class"] = np.where(pd_.p_sup_holm < .05, "SUPERIOR (beyond -delta)", np.where(pd_.p_eq_holm < .05, "equivalent (within +-delta)", np.where(pd_.p_inf_holm < .05, "INFERIOR (beyond +delta)", "inconclusive")))
    pd_["detectable_but_negligible"] = (pd_.lo > 0) & (pd_.hi < DELTA) | (pd_.hi < 0) & (pd_.lo > -DELTA); return pd_
TEAMS = ["fixed_individual", "random_individual"]; MATCHED = ["A_S_aug", "E_S_aug"]
prim = classify([contrast(t, m, "ALL") for t in TEAMS for m in MATCHED]); prim.insert(0, "family", "PRIMARY (Holm over 4)")
sec = classify([contrast(t, m, g) for g in list(GROUPS)[1:] for t in TEAMS for m in MATCHED]); sec.insert(0, "family", "SECONDARY by group (Holm over 12)")
desc_pairs = [(t, b) for t in TEAMS for b in ("clean", "fixed_common_f50" if t.startswith("fixed") else "random_common_R2", "A_aug", "E_aug", "armM")] + [("random_individual", "fixed_individual"), ("A_S_aug", "A_aug"), ("E_S_aug", "E_aug")]
desc = classify([contrast(a, b, g) for g in GROUPS for a, b in desc_pairs]); desc.insert(0, "family", "DESCRIPTIVE (Holm over all listed)")
allc = pd.concat([prim, sec, desc]); allc.to_csv(os.path.join(OUT, "confirmation_contrasts.csv"), index=False)
masking_eff = {t: contrast(t, "clean", "within_feed_degradation") for t in TEAMS}; me_ok = all(v["hi"] < -DELTA for v in masking_eff.values())
sup = {t: all(prim[(prim.a == t) & (prim.b == m)]["class"].iloc[0].startswith("SUPERIOR") for m in MATCHED) for t in TEAMS}
noinc = not (prim["class"] == "inconclusive").any(); nosup = not any(c.startswith("SUPERIOR") for c in prim["class"])
outcome = "A" if any(sup.values()) else ("B" if (nosup and noinc and me_ok) else "C")
lv = pd.DataFrame({g: {m: float(grp_seed0(m, g).mean()) for m in MODELS} for g in GROUPS}); sd_ = pd.DataFrame({g: {m: float(grp_seed0(m, g).std(ddof=1)) if ns > 1 else np.nan for m in MODELS} for g in GROUPS})
def agg(key, scs): return pd.Series({m: np.mean([SC[(m, sd, k)].get(key, np.nan) for sd in SEEDS for k in scs]) for m in MODELS})
au = pd.DataFrame({g: agg("auroc30", GROUPS[g]) for g in GROUPS}); ec = pd.DataFrame({g: agg("ece30", GROUPS[g]) for g in GROUPS})
perseed = pd.DataFrame({m: {sd: float(CELL0[m][i].mean()) for i, sd in enumerate(SEEDS)} for m in MODELS}).T
fmt = lambda d: "```\n" + d.round(5).to_string() + "\n```\n"
def ctable(d): return "```\n" + "\n".join(f"{r['family'][:7]:8s}{r['group'][:14]:15s}{r['a']:18s} - {r['b']:18s} {r['diff']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] seeds {r['seed_diffs']} | Holm p_sup={r['p_sup_holm']:.3f} p_eq={r['p_eq_holm']:.3f} p_inf={r['p_inf_holm']:.3f} -> {r['class']}{' (detectable but negligible)' if r['detectable_but_negligible'] else ''}" for _, r in d.iterrows()) + "\n```\n"
md = [f"# Confirmation tables (auto-generated; seeds {SEEDS}, {nn} networks, B={B}, delta={DELTA:.5f}, G2-native delta sensitivity={DELTA_G2:.5f})\n", "## Mean log loss (mean over seeds; groups)\n", fmt(lv), "## Between-seed SD of mean log loss\n", fmt(sd_), "## Per-seed primary endpoint (ALL scenarios)\n", fmt(perseed), "## AUROC H30 (mean over scenarios in group and seeds)\n", fmt(au), "## ECE H30 (10 bins)\n", fmt(ec),
      "## PRIMARY family\n", ctable(prim), "## Masking effect check (team vs clean team, within-feed degradation; need CI upper < -delta for outcome B)\n", "```\n" + "\n".join(f"{t}: {v['diff']:+.5f} [{v['lo']:+.5f},{v['hi']:+.5f}]" for t, v in masking_eff.items()) + f"\nmasking effect present beyond delta: {me_ok}\n```\n", "## SECONDARY family (by scenario group)\n", ctable(sec), "## DESCRIPTIVE contrasts\n", ctable(desc), f"## OUTCOME (rule in CONFIRMATION_PROTOCOL.md section 5): **{outcome}**\n", f"superior-to-both per team: {sup}; any inconclusive primary: {not noinc}\n"]
open(os.path.join(OUT, "confirmation_tables.md"), "w").write("\n".join(md)); print("\n".join(md))
