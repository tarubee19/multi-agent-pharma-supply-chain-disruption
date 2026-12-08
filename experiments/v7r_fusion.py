"""
Phase 7R - does specialist evidence fusion improve on the Phase 3 forecaster?  (docs/v2/PHASE7R_DESIGN.md §4)

Train: experts per specialist group (Phase 3 cached as-of features + additional buyer-books / propagation features).
Validation: meta-model variants with 2-fold network cross-fitting -> variant SELECTED per horizon on cross-fitted
validation log loss (Phase 3 itself is a candidate). Test: used once, all variants reported, paired network-cluster
bootstrap against Phase 3 (B = 1000 for log loss / Brier, 200 for AUROC / AUPRC). No dataset is regenerated; Phase 3 models are loaded, not retrained.

    python experiments/v7r_fusion.py            -> results/v7r/fusion/{metrics.json, test_table.csv, ...}
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from mapsc.agents_v2 import fusion as FU  # noqa: E402
from mapsc.forecast.predict import RiskForecaster  # noqa: E402

OUT = "results/v7r/fusion"
KEYS = ["scenario_id", "node_id", "tier", "region", "t"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_split(split, fc):
    F = pd.read_parquet(f"cache/v2p3/{split}.parquet")
    F = F.reset_index(drop=True)
    ld = pd.concat([pd.read_parquet(f, columns=["scenario_id", "link_id", "day", "orders_obs", "receipts_obs", "outstanding_obs"])
                    for f in sorted(glob.glob(f"data_v2/{split}/link_daily/*.parquet"))])
    links = pd.read_parquet(f"data_v2/{split}/links.parquet"); nodes = pd.read_parquet(f"data_v2/{split}/nodes_v2.parquet")
    t0 = time.time()
    bb = FU.buyer_books(ld, links, F[["scenario_id", "node_id", "t"]])
    log(split, "buyer books", round(time.time() - t0), "s")
    pp = FU.propagation(F, links, nodes)
    for c in bb.columns:
        F[c] = bb[c].to_numpy()
    for c in pp.columns:
        F[c] = pp[c].to_numpy()
    if split != "train":
        pr = fc.predict_features(F[KEYS + [c for c in fc.cols if c not in KEYS]])
        piv = pr.pivot_table(index=["scenario_id", "node_id", "t"], columns="horizon", values="p_cal_monotone")
        idx = pd.MultiIndex.from_frame(F[["scenario_id", "node_id", "t"]])
        for H in FU.HORIZONS:
            F[f"p3_{H}"] = piv[H].reindex(idx).to_numpy()
    return F


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=brier_score_loss(y, p), logloss=log_loss(y, p))


def boot_diff(df, a, b, B=1000, B_rank=200, seed=0):
    """Paired network-cluster bootstrap of metric(a) - metric(b). Log loss and Brier are sums over rows, so they are
    bootstrapped exactly from per-network sums (B = 1000); AUROC / AUPRC need the full ranking (B_rank = 200)."""
    rng = np.random.default_rng(seed)
    y = df.y.to_numpy(); pa = np.clip(df[a].to_numpy(), 1e-6, 1 - 1e-6); pb = np.clip(df[b].to_numpy(), 1e-6, 1 - 1e-6)
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    g = df.assign(lla=ll(pa), llb=ll(pb), bra=(pa - y) ** 2, brb=(pb - y) ** 2, n=1).groupby("scenario_id")[["lla", "llb", "bra", "brb", "n"]].sum().to_numpy()
    k = len(g)
    idx = rng.integers(0, k, (B, k))
    S = g[idx].sum(1)
    out = dict(logloss=(S[:, 0] - S[:, 1]) / S[:, 4], brier=(S[:, 2] - S[:, 3]) / S[:, 4])
    sids = df.scenario_id.unique(); gi = df.scenario_id.map({s: i for i, s in enumerate(sids)}).to_numpy()
    rows = [np.where(gi == j)[0] for j in range(len(sids))]
    au, ap = [], []
    for _ in range(B_rank):
        ix = np.concatenate([rows[j] for j in rng.integers(0, len(sids), len(sids))])
        if y[ix].sum() == 0:
            continue
        au.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
        ap.append(average_precision_score(y[ix], pa[ix]) - average_precision_score(y[ix], pb[ix]))
    out["auroc"], out["auprc"] = np.array(au), np.array(ap)
    return {k_: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k_, v in out.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    fc = RiskForecaster.load("results/v2/models/selected")
    tr = load_split("train", fc); log("train", tr.shape)
    va = load_split("val", fc); log("val", va.shape)
    te = load_split("test", fc); log("test", te.shape)
    groups = FU.group_columns([c for c in tr.columns if c not in KEYS or c in ("tier", "region")])
    assert set(groups) == set(FU.GROUPS_REORG) | set(FU.GROUPS_ADD), groups.keys()
    owned = sorted(c for g in FU.GROUPS_REORG for c in groups[g])
    assert set(owned) == set(fc.cols), "every Phase 3 column owned by exactly one reorganised group"
    experts = FU.SpecialistExperts(groups)
    res = dict(groups={g: c for g, c in groups.items()}, horizons={})
    chosen, metas, test_rows = {}, {}, []
    for H in FU.HORIZONS:
        y_tr = tr[f"y{H}"].to_numpy(); m = y_tr >= 0
        t0 = time.time()
        experts.fit(tr[m], H, y_tr[m])
        log(f"H{H} experts fitted", round(time.time() - t0), "s")
        vm = va[f"y{H}"].to_numpy() >= 0; V = va[vm].reset_index(drop=True)
        tm = te[f"y{H}"].to_numpy() >= 0; Te = te[tm].reset_index(drop=True)
        lv, lt = experts.predict_logits(V, H), experts.predict_logits(Te, H)
        yv, yt = V[f"y{H}"].to_numpy(), Te[f"y{H}"].to_numpy()
        # ---- validation: 2-fold network cross-fitting of each meta variant
        sids = V.scenario_id.unique(); rng = np.random.default_rng(H)
        fold = dict(zip(sids, rng.permutation(len(sids)) % 2)); fv = V.scenario_id.map(fold).to_numpy()
        cv = {}
        for v in FU.VARIANTS:
            if v == "phase3":
                cv[v] = metrics(yv, V[f"p3_{H}"].to_numpy()); continue
            Z = FU.meta_matrix(lv, V[f"p3_{H}"].to_numpy(), v); p = np.zeros(len(V))
            for k in (0, 1):
                mdl = LogisticRegression(C=1.0, max_iter=400).fit(Z[fv != k], yv[fv != k])
                p[fv == k] = mdl.predict_proba(Z[fv == k])[:, 1]
            cv[v] = metrics(yv, p)
        best = min(cv, key=lambda v: cv[v]["logloss"])
        chosen[H] = best
        log(f"H{H} validation (cross-fitted) log loss:", {v: round(c["logloss"], 5) for v, c in cv.items()}, "-> chosen", best)
        # ---- final metas on all validation, then TEST once
        tcols = {"phase3": Te[f"p3_{H}"].to_numpy()}
        metas[H] = {}
        for v in FU.VARIANTS:
            if v == "phase3":
                continue
            mdl = LogisticRegression(C=1.0, max_iter=400).fit(FU.meta_matrix(lv, V[f"p3_{H}"].to_numpy(), v), yv)
            metas[H][v] = mdl
            tcols[v] = mdl.predict_proba(FU.meta_matrix(lt, Te[f"p3_{H}"].to_numpy(), v))[:, 1]
        D = Te[["scenario_id"]].assign(y=yt, **tcols)
        tm_ = {v: metrics(yt, tcols[v]) for v in tcols}
        ci = {v: boot_diff(D, v, "phase3", seed=H) for v in tcols if v != "phase3"}
        res["horizons"][H] = dict(n_val=int(len(V)), pos_val=int(yv.sum()), n_test=int(len(Te)), pos_test=int(yt.sum()),
                                  validation_crossfit=cv, chosen=best, test=tm_, test_diff_vs_phase3_ci=ci,
                                  meta_coef={v: dict(zip(FU.VARIANTS[v], np.round(m_.coef_[0], 4).tolist())) for v, m_ in metas[H].items()})
        for v in tcols:
            test_rows.append(dict(H=H, variant=v, chosen=v == best, **{k: round(x, 5) for k, x in tm_[v].items()},
                                  **({f"d_{k}_ci": [round(a, 5) for a in ci[v][k]] for k in ci[v]} if v in ci else {})))
        log(f"H{H} TEST:", {v: (round(x["auroc"], 4), round(x["auprc"], 4), round(x["logloss"], 5)) for v, x in tm_.items()})
    experts.save(f"{OUT}/model")
    import joblib
    joblib.dump(dict(chosen=chosen, metas={H: (metas[H][chosen[H]] if chosen[H] != "phase3" else None) for H in chosen}),
                f"{OUT}/model/meta.joblib", compress=3)
    json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1, default=float)
    pd.DataFrame(test_rows).to_csv(f"{OUT}/test_table.csv", index=False)
    log("chosen per horizon:", chosen)


if __name__ == "__main__":
    main()
