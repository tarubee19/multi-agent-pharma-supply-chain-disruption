"""OOD information-degradation transforms for Plan B (inference-only). All functions are pure: they return a COPY of the clean table and never touch labels (y*), identifiers
(scenario_id, node_id), time (t) or static columns (tier, region, net_*). Hidden/corrupted values follow the existing semantics: unavailable = NaN (never 0).
Definitions below were fixed from the G2 schema/generator code BEFORE any model was scored (see OOD_EXPERIMENT_DESIGN.md)."""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
from collections import OrderedDict

SUFFIX_LEVEL = ("last", "mean30", "mean90")            # level statistics (measurement units)
SUFFIX_SCALE = ("d30", "trend")                        # difference / slope statistics (scale with the measurement; unaffected by an additive offset)
STATIC = ("tier", "region")                            # + every column starting with 'net_'
LAG_STEP = 14                                          # rows are sampled every 14 days (gen2.generate step=14)

# ---- A. correlated feature-group failure: disjoint groups defined by the generator's DATA-SOURCE / latent-driver structure ------------------------------------------------
GROUPS = OrderedDict([
    ("quality_measurement", ["batch_reject_rate", "deviations", "open_investigations", "release_delay_days"]),          # driven by the node quality factor (Sq); one quality-system extract
    ("delivery_performance", ["otif_rate", "fulfil_cv", "responsiveness_days", "utilisation", "lead_time_dev_days"]),   # driven by logistics/execution factors (Sl, Se); one fulfilment-system extract
    ("finance_signals", ["credit_risk_score", "payment_terms_stress_days"]),                                            # driven by the financial factor (Sf); one credit/payment extract
    ("external_regional", ["ext_storm", "ext_port", "ext_trade_risk", "al_region_eventrep", "al_region_vague"]),         # region-group-level external feeds (shared by all nodes of a network-region)
])                                                                                                                       # 5th group 'alert_pipeline' = every other al_* unit (derived below)
CORR_Q = {"corr_q20": 0.2, "corr_q40": 0.4, "corr_q60": 0.6}

# ---- C. value corruption --------------------------------------------------------------------------------------------------------------------------------------------------
BIAS_SIGNALS = ["otif_rate", "lead_time_dev_days", "fulfil_cv", "responsiveness_days", "batch_reject_rate", "deviations", "open_investigations", "release_delay_days", "credit_risk_score", "payment_terms_stress_days"]
GOOD_HIGH = {"otif_rate"}                              # higher = better; others: higher = worse. Optimistic under-reporting moves every monitored indicator toward 'healthy'
BIAS_B = {"bias_b15": 0.15, "bias_b30": 0.30, "bias_b50": 0.50}
NOISE_SIGNALS = ["otif_rate", "lead_time_dev_days", "fulfil_cv", "responsiveness_days", "batch_reject_rate", "release_delay_days", "credit_risk_score", "payment_terms_stress_days"]    # continuous (counts excluded)
NOISE_K = {"noise_k25": 0.25, "noise_k50": 0.5, "noise_k100": 1.0}
RANGE = {"otif_rate": (0.0, 1.0), "lead_time_dev_days": (-np.inf, np.inf), "fulfil_cv": (0.0, np.inf), "responsiveness_days": (0.0, np.inf), "batch_reject_rate": (0.0, np.inf),
         "release_delay_days": (0.0, np.inf), "credit_risk_score": (0.0, 100.0), "payment_terms_stress_days": (0.0, np.inf)}            # physical ranges used by the generator

# ---- B. stale information ------------------------------------------------------------------------------------------------------------------------------------------
STALE = {"stale_p25_L28": (0.25, 2), "stale_p50_L28": (0.5, 2), "stale_p75_L28": (0.75, 2), "stale_p50_L14": (0.5, 1), "stale_p50_L56": (0.5, 4)}      # (fraction of units stale, lag in ROWS of 14 days)
MAX_LAG_ROWS = 4
HEADLINE = {"corr": "corr_q40", "stale": "stale_p50_L28", "bias": "bias_b30", "noise": "noise_k50"}
MECH = {**{k: "corr" for k in CORR_Q}, **{k: "stale" for k in STALE}, **{k: "bias" for k in BIAS_B}, **{k: "noise" for k in NOISE_K}}
SCENARIOS = ["clean"] + list(CORR_Q) + list(STALE) + list(BIAS_B) + list(NOISE_K)
PROTECTED = ["scenario_id", "node_id", "t", "y7", "y14", "y30", "y60"]


def is_static(c): return c in STATIC or c.startswith("net_")
def feature_units(cols):
    u = OrderedDict()
    for c in cols: u.setdefault(c.split("__")[0] if "__" in c else c, []).append(c)
    return u
def dynamic_units(cols): return OrderedDict((k, v) for k, v in feature_units(cols).items() if not any(is_static(c) for c in v))
def all_groups(cols):
    """5 disjoint groups covering every dynamic unit; the 5th (alert_pipeline) is every al_* unit not named in the explicit groups."""
    dyn = list(dynamic_units(cols)); named = {u for v in GROUPS.values() for u in v}; g = OrderedDict((k, list(v)) for k, v in GROUPS.items())
    g["alert_pipeline"] = [u for u in dyn if u.startswith("al_") and u not in named]; return g
def net_index(X): return np.unique(X.scenario_id.to_numpy(), return_inverse=True)


def _setnan(Xd, cols, rowmask):
    for c in cols:
        v = Xd[c].to_numpy(np.float32, copy=True); v[rowmask] = np.nan; Xd[c] = v


def corr_failure(X, cols, q, seed):
    """Each network's dynamic groups fail JOINTLY with probability q (persistent for every row/node of the network); if all groups would fail one random group is kept. Failed group columns -> NaN."""
    G = all_groups(cols); names = list(G); un = feature_units(cols); nets, inv = net_index(X); rng = np.random.default_rng(seed)
    fail = rng.random((len(nets), len(names))) < q; allf = fail.all(1)
    for i in np.where(allf)[0]: fail[i, rng.integers(len(names))] = False
    Xd = X.copy()
    for j, g in enumerate(names):
        cc = [c for u in G[g] for c in un[u]]; _setnan(Xd, cc, fail[inv, j])
    return Xd, pd.DataFrame(fail, index=nets, columns=names)


def row_in_node(X):
    """position of each row within its (scenario_id,node_id) series ordered by t, plus the source-row helper; asserts regular 14-day sampling."""
    key = X.scenario_id.astype(str) + "|" + X.node_id.astype(str); o = np.lexsort((X.t.to_numpy(), key.to_numpy())); pos = np.empty(len(X), int)
    ks = key.to_numpy()[o]; first = np.r_[True, ks[1:] != ks[:-1]]; grp_start = np.maximum.accumulate(np.where(first, np.arange(len(X)), 0)); pos[o] = np.arange(len(X)) - grp_start
    return pos, o
def valid_rows(X, min_pos=MAX_LAG_ROWS): pos, _ = row_in_node(X); return pos >= min_pos


def stale(X, cols, p, lag_rows, seed):
    """For each network a fraction p of its DYNAMIC signal units is stale: every column of the unit equals the value the SAME node's feed showed lag_rows*14 days earlier (a complete earlier as-of snapshot).
    Sources are always strictly earlier rows of the same node (no future information); labels/ids/t/static columns are untouched. Requires rows with within-node position >= lag_rows (see valid_rows)."""
    un = dynamic_units(cols); names = list(un); nets, inv = net_index(X); rng = np.random.default_rng(seed); nh = int(np.floor(p * len(names) + 0.5))
    H = np.zeros((len(nets), len(names)), bool)
    for i in range(len(nets)): H[i, rng.choice(len(names), nh, replace=False)] = True
    pos, o = row_in_node(X); src = np.full(len(X), -1); src[o[lag_rows:]] = o[:-lag_rows]
    ok = (pos >= lag_rows) & (src >= 0); s2 = np.where(ok, src, 0)
    assert np.all(X.t.to_numpy()[ok] - X.t.to_numpy()[s2[ok]] == LAG_STEP * lag_rows), "irregular sampling"
    assert np.all(X.node_id.to_numpy()[ok] == X.node_id.to_numpy()[s2[ok]]) and np.all(X.scenario_id.to_numpy()[ok] == X.scenario_id.to_numpy()[s2[ok]])
    Xd = X.copy()
    for j, u in enumerate(names):
        rows = H[inv, j] & ok
        for c in un[u]:
            v = Xd[c].to_numpy(np.float32, copy=True); v[rows] = X[c].to_numpy(np.float32)[s2[rows]]; Xd[c] = v
    return Xd, pd.DataFrame(H, index=nets, columns=names)


def bias(X, cols, b):
    """Systematic optimistic under-reporting (gain bias a=1-b): every level statistic x -> a*x (x -> b + a*x for the good-high indicator otif_rate, i.e. 1-(1-x)(1-b)); d30 and trend scale by a;
    z, age, n90, never are invariant under an affine map and are left unchanged. NaN stays NaN."""
    a = 1.0 - b; Xd = X.copy()
    for s in BIAS_SIGNALS:
        off = b if s in GOOD_HIGH else 0.0
        for sfx in SUFFIX_LEVEL:
            c = f"{s}__{sfx}"
            if c in cols: Xd[c] = (X[c].to_numpy(np.float32) * a + off).astype(np.float32)
        for sfx in SUFFIX_SCALE:
            c = f"{s}__{sfx}"
            if c in cols: Xd[c] = (X[c].to_numpy(np.float32) * a).astype(np.float32)
    return Xd


def noise_scales(train_table):
    """feature-specific scale = std of the signal's 'last' statistic over the TRAIN split (never evaluation data)."""
    return {s: float(np.nanstd(train_table[f"{s}__last"].to_numpy(np.float32))) for s in NOISE_SIGNALS}


def noise(X, cols, k, scales, seed):
    """Latest-reading measurement noise: last += k*scale_s*eps (eps~N(0,1) independent per row and signal), clipped to the physical range; d30 shifts by the realised change in 'last' (d30=last-mean30);
    aggregates (mean30/mean90), z, trend are not recomputed (documented approximation). NaN stays NaN."""
    rng = np.random.default_rng(seed); Xd = X.copy()
    for s in NOISE_SIGNALS:
        eps = rng.standard_normal(len(X)).astype(np.float32); c = f"{s}__last"; last = X[c].to_numpy(np.float32); lo, hi = RANGE[s]
        new = np.clip(last + np.float32(k * scales[s]) * eps, lo, hi).astype(np.float32); Xd[c] = new
        d = f"{s}__d30"
        if d in cols: Xd[d] = (X[d].to_numpy(np.float32) + (new - last)).astype(np.float32)
    return Xd


def build_scenario(X, cols, name, seed, scales):
    """-> (degraded table, info). `seed` is the model seed; the realisation depends only on (scenario, seed) so every model family sees the same table."""
    base = {"corr": 31000, "stale": 32000, "bias": 33000, "noise": 34000}
    if name == "clean": return X, None
    m = MECH[name]; s = base[m] + 100 * seed + sum(map(ord, name)) % 97
    if m == "corr": return corr_failure(X, cols, CORR_Q[name], s)
    if m == "stale": p, L = STALE[name]; return stale(X, cols, p, L, s)
    if m == "bias": return bias(X, cols, BIAS_B[name]), None
    return noise(X, cols, NOISE_K[name], scales, s), None
