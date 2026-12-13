"""Task 1 (Phase 4): replicate the silent-corruption study with independent corruption draws (supersedes the single-draw P4b, which stays EXPLORATORY).
For one training seed: TEST split; per independent draw d (2 per seed) a fresh random 40% sample of test networks and fresh corruption randomness;
for each of the 6 feeds and 5 corruption conditions (shuffle 50%/100% of networks, additive Gaussian noise 1 sd / 2 sd, stuck-at-validation-median 100%) the SAME corrupted table
(availability flag stays 'available': the corruption is silent) is scored by every architecture (A, A_aug, F=C3, D, E, E_aug); damage = corrupted - clean loss per network.
Raw probabilities (no calibration), H = 30 and 60. Stores per-network damage for network-level bootstrap (see corruption_aggregate.py). Holdout never touched.
    SEED=0 python .../corruption_replication.py       (SMOKE=1 for a quick check)"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
import numpy as np, pandas as pd, joblib
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.coordination.coordinator import SPECS
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
SEED = int(os.environ.get("SEED", "0")); SMOKE = bool(os.environ.get("SMOKE")); CACHE = A.CACHE.replace("tables", ""); HS = (30, 60); NDRAW = 2
log = lambda *a: print(time.strftime("%H:%M:%S"), "corr seed", SEED, *a, flush=True)
bundle = joblib.load(os.path.join(CACHE, "arch_bundle.joblib" if SEED == 0 else f"arch_bundle_seed{SEED}.joblib")); sysm = bundle["sysm"]
ea = joblib.load(os.path.join(CACHE, f"e_aug_seed{SEED}.joblib"))
va, X = A.table("val"), A.table("test")
nets_all = np.unique(X.scenario_id.to_numpy())
if SMOKE: X = X[X.scenario_id.isin(nets_all[:30])].reset_index(drop=True); nets_all = nets_all[:30]
cx = INF.Cache(bundle, X); log("clean specialists cached")
CONT = lambda c: c not in ("tier", "region") and not c.endswith(("__never", "__age", "__n30", "__n90", "__n180", "__n_open", "__revisions", "__cancelled30")) and not c.startswith("net_")
ccols = {s: [c for c in sysm.groups[s] if CONT(c)] for s in SPECS}; allnum = [c for s in SPECS for c in ccols[s]]
sd_val = va[allnum].std(); med_val = va[allnum].median()
CONDS = [("shuffle", 0.5), ("shuffle", 1.0), ("noise", 1.0), ("noise", 2.0), ("stuck", 1.0)]
if SMOKE: CONDS = CONDS[:2]
def corrupt(Xs, s, mech, sev, rng, net_ids):
    Xc = Xs.copy(); cc = ccols[s] if mech != "shuffle" else [c for c in sysm.groups[s] if c not in ("tier", "region")]
    pick = rng.random(len(net_ids)) < sev if sev < 1 else np.ones(len(net_ids), bool); chosen = set(net_ids[pick]); rows = np.where(Xs.scenario_id.isin(chosen).to_numpy())[0]
    if len(rows) == 0 or not cc: return Xc
    if mech == "shuffle":
        src = rows[rng.permutation(len(rows))]
        for c in cc: v = Xs[c].to_numpy(copy=True); v[rows] = Xs[c].to_numpy()[src]; Xc[c] = v
    else:
        for c in cc:
            v = Xs[c].to_numpy(np.float64, copy=True); ok = ~np.isnan(v[rows]); r = rows[ok]
            v[r] = (v[r] + rng.normal(0, sev * sd_val[c], len(r))) if mech == "noise" else med_val[c]
            Xc[c] = v.astype(np.float32)
    return Xc
class FakeCache(INF.Cache):
    def __init__(self, b, Xs, spec): self.b, self.X, self.spec, self._single = b, Xs, spec, {}
def ea_pred(Xm):
    pr = ea["agent"].predict(Xm); ev = evidence_arrays(Xm, sysm.cols); out = {}
    for H in HS:
        mdl, th = ea["meta"][H]; sf = dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **ev); out[H] = mdl.predict(SY.single_agent_features(sf, Xm, H, th))
    return out
def score(Xs, cache, key, gi, nn):
    res = {}; pe = ea_pred(Xs)
    for H in HS:
        v = INF.variants(bundle, Xs, H, cache=cache, key=key, which=("A", "C", "D", "E")); v["E_aug"] = pe[H]
        y = Xs[f"y{H}"].to_numpy(); mk = y >= 0
        for k in ("A", "A_aug", "C3_gbm", "D", "E_single_agent", "E_aug"):
            ll = EM.logloss_vec(y[mk], EM.clip(v[k][mk])); res[(H, k)] = (np.bincount(gi[mk], weights=ll, minlength=nn), np.bincount(gi[mk], minlength=nn))
    return res
out = {}; t0 = time.time()
for d in range(NDRAW):
    rng = np.random.default_rng(1000 * SEED + 17 * d + 3); sub = np.sort(rng.choice(len(nets_all), int(0.4 * len(nets_all)), replace=False)); net_ids = nets_all[sub]
    rm = X.scenario_id.isin(set(net_ids)).to_numpy(); Xs = X[rm].reset_index(drop=True); spec = {s: {k: v[rm] for k, v in cx.spec[s].items()} for s in SPECS}
    _, gi = np.unique(Xs.scenario_id.to_numpy(), return_inverse=True); nn = len(net_ids)
    clean = score(Xs, FakeCache(bundle, Xs, spec), f"clean{d}", gi, nn); out[("meta", d)] = dict(nets=net_ids)
    for j, s in enumerate(SPECS):
        for ci, (mech, sev) in enumerate(CONDS):
            r2 = np.random.default_rng(100000 * SEED + 1000 * d + 100 * j + ci); Xc = corrupt(Xs, s, mech, sev, r2, net_ids)
            sp = dict(spec); sp[s] = sysm.agents[s].predict(Xc); cc = FakeCache(bundle, Xc, sp)
            sc = score(Xc, cc, f"c{d}_{s}_{mech}_{sev}", gi, nn)
            for key, (sm, n) in sc.items():
                cs, cn = clean[key]; out[(d, s, mech, sev) + key] = (sm - cs) / np.maximum(n, 1)       # per-network damage (corrupted - clean mean loss)
        log("draw", d, "feed", s, round(time.time() - t0), "s")
joblib.dump(out, os.path.join(A.PKG, "results", "corruption", f"seed{SEED}{'_smoke' if SMOKE else ''}.joblib")); log("saved")
