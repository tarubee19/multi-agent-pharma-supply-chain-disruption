"""Phase 5: does the D vs failure-aware-centralised comparison vary by disruption type? (test split of the chosen environment; analysis only.)
For H=30 and availability 100% / 50% (random persistent, same matrices as the main evaluation), per training seed:
  * positive-row log loss by upcoming onset type (mean -log p over rows whose next onset in (t,t+30] has that type), raw probabilities;
  * sensitivity by type at a 5% alert rate (threshold = 95th percentile of the variant's own scores in that scenario).
Paired differences D - A_aug and D - E_aug with network-cluster bootstrap CIs; seed SD across seeds.
    ENV=g1 PRE= SEEDS=0,1,2 python .../type_analysis.py        ENV=g2 PRE=g2_ SEEDS=0,1,2 ...
"""
import os, sys, time, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
ENV = os.environ.get("ENV", "g1"); PRE = os.environ.get("PRE", ""); SEEDS = [int(x) for x in os.environ.get("SEEDS", "0").split(",")]
if ENV == "g2": os.environ["GEN"] = "g2"
from research.pharma_mas_forecasting.src.adapters import mapsc_adapter as A
from research.pharma_mas_forecasting.src.architecture import inference as INF, system as SY
from research.pharma_mas_forecasting.src.agents.specialist import evidence_arrays
from research.pharma_mas_forecasting.src.evaluation import metrics as EM
H = 30; CACHE = A.CACHE.replace("tables", ""); log = lambda *a: print(time.strftime("%H:%M:%S"), ENV, *a, flush=True)
X = A.table("test")
if ENV == "g2": typ = pd.read_parquet(os.path.join(A.G2DIR, "test_meta.parquet")).next_type.to_numpy()
else:
    from mapsc.forecast.labels import build_node_labels
    on = build_node_labels(A.DATA_ROOT, "test")["onsets"]; mp = {(s, n, d): t for s, n, d, t in zip(on.scenario_id, on.node_id, on.onset_day, on.event_type)}
    typ = np.array([mp.get((s, n, t + int(dd)), "none") if dd > 0 else "none" for s, n, t, dd in zip(X.scenario_id, X.node_id, X.t, X.days_to_onset)])
y = X[f"y{H}"].to_numpy(); pos = (y == 1); ug, gi = np.unique(X.scenario_id.to_numpy(), return_inverse=True)
types = sorted(set(typ[pos])); log("types among positives:", {t: int((typ[pos] == t).sum()) for t in types})
rng = np.random.default_rng(11); B = 1000; rows = []; per_seed = {}
for seed in SEEDS:
    b = joblib.load(os.path.join(CACHE, PRE + ("arch_bundle.joblib" if seed == 0 else f"arch_bundle_seed{seed}.joblib"))); ea = joblib.load(os.path.join(CACHE, f"{PRE}e_aug_seed{seed}.joblib")); sysm = b["sysm"]; c = INF.Cache(b, X)
    for q in (0.0, 0.5):
        av = SY.avail_matrix(X, q, 5000 + seed); Xm = X if q == 0 else SY.mask_columns(X, av, sysm.groups)
        v = INF.variants(b, X, H, avail=av, cache=c, key=f"t{q}", which=("A", "C", "D", "E"))
        pr = ea["agent"].predict(Xm); mdl, th = ea["meta"][H]; v["E_aug"] = mdl.predict(SY.single_agent_features(dict(basic=pr[("basic", H)], deep=pr[("deep", H)], **evidence_arrays(Xm, sysm.cols)), Xm, H, th))
        for k in ("A_aug", "D", "E_aug", "C3_gbm"):
            p = EM.clip(v[k]); thr = np.quantile(p[y >= 0], 0.95)
            for t in types:
                m = pos & (typ == t); per_seed[(seed, q, k, t)] = dict(nll=-np.log(p[m]), sens=(p[m] >= thr).astype(float), rows=np.where(m)[0])
    log("seed", seed, "done")
for q in (0.0, 0.5):
    for t in types:
        for a_, b_ in (("D", "A_aug"), ("D", "E_aug"), ("C3_gbm", "D")):
            for met in ("nll", "sens"):
                ds = [per_seed[(s, q, a_, t)][met] - per_seed[(s, q, b_, t)][met] for s in SEEDS]; rws = per_seed[(SEEDS[0], q, a_, t)]["rows"]
                est = [d.mean() for d in ds]; dm = np.mean(ds, 0); g = gi[rws]; sums = np.bincount(g, weights=dm, minlength=len(ug)); cnt = np.bincount(g, minlength=len(ug)); ix = rng.integers(0, len(ug), (B, len(ug)))
                bt = sums[ix].sum(1) / np.maximum(cnt[ix].sum(1), 1)
                rows.append(dict(env=ENV, availability_pct=int(100 * (1 - q)), type=t, n_pos=len(rws), A=a_, B=b_, metric=met, diff=float(np.mean(est)), seed_sd=float(np.std(est, ddof=1)) if len(est) > 1 else np.nan, lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5))))
D = pd.DataFrame(rows); os.makedirs(os.path.join(A.PKG, "results", "types"), exist_ok=True); D.to_csv(os.path.join(A.PKG, "results", "types", f"type_analysis_{ENV}.csv"), index=False)
pd.set_option("display.width", 200); print(D[(D.A == "D") & (D.B == "A_aug")].round(4).to_string())
