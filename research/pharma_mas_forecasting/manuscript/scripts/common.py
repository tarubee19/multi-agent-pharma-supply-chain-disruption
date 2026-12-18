"""Shared loading and bootstrap utilities for the manuscript figures/tables.
Everything is read from stored experiment artifacts (per-network score sums); nothing is typed in by hand.
The bootstrap reproduces PLAN_B/evaluation/confirmation_analysis.py exactly (rng seed 12345, B = 4000, two-way: seeds x networks)."""
import os, sys, glob, json
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MS = os.path.abspath(os.path.join(HERE, ".."))                       # manuscript/
PKG = os.path.abspath(os.path.join(MS, ".."))                        # research/pharma_mas_forecasting
REPO = os.path.abspath(os.path.join(PKG, "..", ".."))
CONF = os.path.join(PKG, "PLAN_B", "results", "confirmation")
OOD = os.path.join(PKG, "PLAN_B", "ood_experiment", "results")
for p in (REPO,):
    if p not in sys.path: sys.path.insert(0, p)

B = 4000
DELTA_RETRO = float(np.mean([0.0006389224287301064, 0.001354773645547743, 0.0017853319819184942, 0.0031586230704017462]))
_g2 = json.load(open(os.path.join(PKG, "results", "final", "margin_g2.json")))
DELTA_G2 = float(np.mean([_g2[h]["delta_logloss_per_1pp"] for h in ("7", "14", "30", "60")]))

# display names and styles (colour-blind safe, Okabe-Ito)
NAMES = {"clean": "Clean-trained team", "fixed_individual": "S-fixed team", "random_individual": "S-random team",
         "A_S_aug": "Centralised A$_{S}$-aug", "E_S_aug": "Single-agent E$_{S}$-aug", "A_aug": "Centralised A-aug (feed-level only)",
         "E_aug": "Single-agent E-aug (feed-level only)"}
SHORT = {"clean": "Clean team", "fixed_individual": "S-fixed team", "random_individual": "S-random team", "A_S_aug": "A$_S$-aug", "E_S_aug": "E$_S$-aug", "A_aug": "A-aug", "E_aug": "E-aug"}
COL = {"clean": "#4d4d4d", "fixed_individual": "#e69f00", "random_individual": "#0072b2", "A_S_aug": "#009e73", "E_S_aug": "#cc79a7", "A_aug": "#56b4e9", "E_aug": "#d55e00"}
MK = {"clean": "o", "fixed_individual": "s", "random_individual": "D", "A_S_aug": "^", "E_S_aug": "v", "A_aug": "x", "E_aug": "+"}
LS = {"clean": "-", "fixed_individual": "-", "random_individual": "-", "A_S_aug": "--", "E_S_aug": "--", "A_aug": ":", "E_aug": ":"}

CONF_SCEN = ["avail100", "avail75", "avail50", "avail25", "deg25", "deg50", "deg75", "down_external", "down_compliance", "down_internal"]
CONF_GROUPS = {"ALL": CONF_SCEN, "feed_outage": CONF_SCEN[:4], "within_feed_degradation": CONF_SCEN[4:7], "compound": CONF_SCEN[7:]}


def load_conf():
    SC = {}
    for f in sorted(glob.glob(os.path.join(CONF, "confirm_scores_seeds*.joblib"))): SC.update(joblib.load(f))
    return SC


def load_ood():
    SC = {}
    for f in sorted(glob.glob(os.path.join(OOD, "ood_scores_seed*.joblib"))): SC.update(joblib.load(f))
    return SC


class Boot:
    """Two-way (seed x network) bootstrap over per-network log-loss sums. Models share the same resample (paired)."""
    def __init__(self, SC, scen_list, models, B=B):
        self.SC, self.scen, self.models, self.B = SC, list(scen_list), list(models), B
        self.seeds = sorted({k[1] for k in SC}); self.ns = len(self.seeds)
        any_ = next(iter(SC.values())); self.nn = any_["S"].shape[0]
        self.S = {m: np.stack([np.stack([SC[(m, sd, k)]["S"] for k in self.scen]) for sd in self.seeds]) for m in self.models}
        self.N = {m: np.stack([np.stack([SC[(m, sd, k)]["N"] for k in self.scen]) for sd in self.seeds]) for m in self.models}
        rng = np.random.default_rng(12345)
        self.C = np.stack([np.bincount(rng.integers(0, self.nn, self.nn), minlength=self.nn) for _ in range(B)]).astype(float)
        self.SI = rng.integers(0, self.ns, (B, self.ns))
        self.cell0 = {m: self._cell(m, np.ones((1, self.nn)))[0] for m in self.models}         # [seed, scen]
        self.cellB = {m: self._cell(m, self.C) for m in self.models}                              # [b, seed, scen]

    def _cell(self, m, Cm):
        return (np.einsum("bn,sknh->bskh", Cm, self.S[m]) / np.einsum("bn,sknh->bskh", Cm, self.N[m])).mean(-1)

    def idx(self, scen): return [self.scen.index(k) for k in (scen if isinstance(scen, (list, tuple)) else [scen])]

    def point(self, m, scen): return self.cell0[m][:, self.idx(scen)].mean(1)                    # per seed
    def boot(self, m, scen):
        G = self.cellB[m][:, :, self.idx(scen)].mean(2); return np.take_along_axis(G, self.SI, 1).mean(1)

    def mean_ci(self, m, scen):
        d = self.boot(m, scen); return float(self.point(m, scen).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    def diff(self, a, b, scen, delta=DELTA_RETRO):
        d0 = self.point(a, scen) - self.point(b, scen); db = self.boot(a, scen) - self.boot(b, scen); q = lambda x: (np.sum(x) + 1) / (self.B + 1)
        return dict(a=a, b=b, scen=str(scen), diff=float(d0.mean()), lo=float(np.percentile(db, 2.5)), hi=float(np.percentile(db, 97.5)), seed_diffs=d0,
                    n_same=int(max((d0 < 0).sum(), (d0 > 0).sum())), p_sup=q(db >= -delta), p_inf=q(db <= delta), p_eq=max(q(db >= delta), q(db <= -delta)))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p, dtype=float); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj


def classify(rows):
    df = pd.DataFrame(rows)
    for c in ("p_sup", "p_inf", "p_eq"): df[c + "_holm"] = holm(df[c].to_numpy())
    df["class"] = np.where(df.p_sup_holm < .05, "superior", np.where(df.p_eq_holm < .05, "equivalent", np.where(df.p_inf_holm < .05, "inferior", "inconclusive")))
    return df
