"""Phase 3 figures from results/v2/phase3_metrics.json and results/v2/phase3_predictions/*.parquet."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

M = json.load(open("results/v2/phase3_metrics.json"))
FIG = "figures/v2"; os.makedirs(FIG, exist_ok=True)
HS = [7, 14, 30, 60]
FAMS = ["base_rate", "logistic", "random_forest", "hgb", "lightgbm"]
COL = {"base_rate": "#9e9e9e", "logistic": "#1f77b4", "random_forest": "#2ca02c", "hgb": "#d62728", "lightgbm": "#9467bd"}
SPL = ["test", "test_ood_severe", "test_ood_network", "test_ood_noise", "test_ood_signal"]
P = pd.read_parquet("results/v2/phase3_predictions/test.parquet")
sel = {H: M["eval"]["test"][f"H{H}"]["selected"] for H in HS}

# PR + ROC curves (test)
for kind in ("pr", "roc"):
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, H in zip(axs, HS):
        for f in FAMS:
            d = P[(P.horizon == H) & (P.model == f)]
            if kind == "pr":
                pr, rc, _ = precision_recall_curve(d.y, d.p_cal); ax.plot(rc, pr, color=COL[f], lw=2.2 if f == sel[H] else 1.1,
                                                                       label=f"{f}{' (selected)' if f == sel[H] else ''} AP={M['eval']['test'][f'H{H}'][f]['cal']['auprc']:.3f}")
            else:
                fp, tp, _ = roc_curve(d.y, d.p_cal); ax.plot(fp, tp, color=COL[f], lw=2.2 if f == sel[H] else 1.1,
                                                             label=f"{f} AUROC={M['eval']['test'][f'H{H}'][f]['cal']['auroc']:.3f}")
        if kind == "pr":
            ax.axhline(d.y.mean(), color="k", ls=":", lw=1, label=f"base rate {d.y.mean():.4f}"); ax.set_xlabel("recall"); ax.set_ylabel("precision")
            ax.set_ylim(0, min(1, 6 * d.y.mean() + 0.05))
        else:
            ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.set_title(f"H = {H} days (test)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/p3_{kind}_curves.png", dpi=110); plt.close(fig)

# reliability: raw vs calibrated, selected model, test
fig, axs = plt.subplots(1, 4, figsize=(20, 4.6))
for ax, H in zip(axs, HS):
    d = P[(P.horizon == H) & (P.model == sel[H])]
    for col, lab, c in (("p_raw", "raw", "#ff7f0e"), ("p_cal", "calibrated (val-fitted)", "#1f77b4")):
        q = np.unique(np.quantile(d[col], np.linspace(0, 1, 16)))
        b = np.clip(np.searchsorted(q, d[col], "right") - 1, 0, len(q) - 2)
        g = d.assign(b=b).groupby("b").agg(p=(col, "mean"), o=("y", "mean"), n=("y", "size"))
        se = np.sqrt(g.o * (1 - g.o) / g.n)
        ax.errorbar(g.p, g.o, yerr=1.96 * se, marker="o", ms=4, color=c, label=lab, capsize=2)
    m = max(d.p_cal.quantile(0.995), d.y.mean() * 4); ax.plot([0, m], [0, m], "k:"); ax.set_xlim(0, m); ax.set_ylim(0, m * 1.3)
    ax.set_title(f"H={H}: {sel[H]}, ECE raw {M['eval']['test'][f'H{H}'][sel[H]]['raw']['ece_q15']:.4f} -> cal {M['eval']['test'][f'H{H}'][sel[H]]['cal']['ece_q15']:.4f}", fontsize=9)
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency"); ax.legend(fontsize=8)
fig.suptitle("Reliability on TEST (15 equal-count bins, 95% binomial intervals); calibrators fitted on validation only")
fig.tight_layout(); fig.savefig(f"{FIG}/p3_reliability.png", dpi=110); plt.close(fig)

# calibration comparison (ECE + Brier skill, raw vs cal, all families, test)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
w = 0.18
for i, f in enumerate(FAMS):
    er = [M["eval"]["test"][f"H{H}"][f]["raw"]["ece_q15"] for H in HS]; ec = [M["eval"]["test"][f"H{H}"][f]["cal"]["ece_q15"] for H in HS]
    x = np.arange(4) + (i - 2) * w
    axs[0].bar(x, er, w, color=COL[f], alpha=0.35); axs[0].bar(x, ec, w, color=COL[f], label=f, edgecolor="k", lw=0.4, fill=False, hatch="//")
    bs = [1 - M["eval"]["test"][f"H{H}"][f]["cal"]["brier"] / M["eval"]["test"][f"H{H}"]["base_rate"]["cal"]["brier"] for H in HS]
    axs[1].bar(x, bs, w, color=COL[f], label=f)
axs[0].set_xticks(range(4), [f"H={H}" for H in HS]); axs[0].set_title("ECE on test: shaded = raw, hatched = calibrated"); axs[0].legend(fontsize=8)
axs[1].set_xticks(range(4), [f"H={H}" for H in HS]); axs[1].axhline(0, color="k", lw=0.8); axs[1].set_title("Brier skill vs base-rate model (test, calibrated)")
fig.tight_layout(); fig.savefig(f"{FIG}/p3_calibration_comparison.png", dpi=110); plt.close(fig)

# performance by horizon (AUPRC lift and AUROC with test bootstrap CIs)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
for f in FAMS:
    lift = [M["eval"]["test"][f"H{H}"][f]["cal"]["auprc_lift"] for H in HS]
    au = [M["eval"]["test"][f"H{H}"][f]["cal"]["auroc"] for H in HS]
    lo = [M["eval"]["test"][f"H{H}"]["bootstrap"][f]["auroc"]["lo"] for H in HS]; hi = [M["eval"]["test"][f"H{H}"]["bootstrap"][f]["auroc"]["hi"] for H in HS]
    axs[0].plot(HS, lift, "o-", color=COL[f], label=f); axs[1].errorbar(HS, au, yerr=[np.subtract(au, lo), np.subtract(hi, au)], fmt="o-", color=COL[f], label=f, capsize=3)
axs[0].set_title("AUPRC / base rate (test)"); axs[1].set_title("AUROC (test, 95% network-cluster bootstrap)")
for a in axs:
    a.set_xlabel("horizon H (days)"); a.legend(fontsize=8); a.set_xticks(HS)
fig.tight_layout(); fig.savefig(f"{FIG}/p3_by_horizon.png", dpi=110); plt.close(fig)

# OOD degradation (selected model)
fig, axs = plt.subplots(1, 4, figsize=(20, 4.3))
for ax, (key, lab) in zip(axs, [("auroc", "AUROC"), ("auprc_lift", "AUPRC / base rate"), ("ece_q15", "ECE (calibrated)"), ("recall5", "recall @ top-5% budget")]):
    for H in HS:
        vals = []
        for sp in SPL:
            r = M["eval"][sp][f"H{H}"][sel[H]]
            vals.append(r["budget"]["top5pct"]["recall"] if key == "recall5" else r["cal"][key])
        ax.plot(range(len(SPL)), vals, "o-", label=f"H={H}")
    ax.set_xticks(range(len(SPL)), [s.replace("test_ood_", "ood_") for s in SPL], rotation=25); ax.set_title(lab); ax.legend(fontsize=7)
fig.suptitle("Selected model under distribution shift (no retraining or recalibration on OOD labels)")
fig.tight_layout(); fig.savefig(f"{FIG}/p3_ood.png", dpi=110); plt.close(fig)

# ablations H=30 with paired CIs vs H_all
A = M["ablation"]["H30"]; keys = [k for k in A if not k.startswith("bootstrap")]
bt = A.get("bootstrap_test_paired", {})
fig, ax = plt.subplots(figsize=(11, 5))
v = [A[k]["test"]["auprc"] for k in keys]
err = [[A[k]["test"]["auprc"] - bt[k]["auprc"]["lo"] for k in keys], [bt[k]["auprc"]["hi"] - A[k]["test"]["auprc"] for k in keys]] if bt else None
ax.barh(range(len(keys)), v, xerr=err, color=["#d62728" if k == "H_all" else "#7f7f7f" for k in keys], capsize=3)
ax.axvline(A["A_base_rate"]["test"]["base_rate"], color="k", ls=":", label="positive base rate")
ax.set_yticks(range(len(keys)), keys); ax.invert_yaxis(); ax.set_xlabel("test AUPRC (Platt-calibrated HGB, 95% cluster bootstrap)"); ax.legend()
ax.set_title("Feature-family ablation, H = 30")
fig.tight_layout(); fig.savefig(f"{FIG}/p3_ablation_H30.png", dpi=110); plt.close(fig)

# recall vs alert budget (test, H=30)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, H in zip(axs, (14, 30)):
    for f in FAMS:
        d = P[(P.horizon == H) & (P.model == f)]
        rk = d.groupby("t").p_cal.rank(ascending=False, method="first"); nd = d.groupby("t").p_cal.transform("size")
        bud = np.linspace(0.005, 0.3, 40)
        rec = [((rk <= np.ceil(b * nd)) & (d.y == 1)).sum() / d.y.sum() for b in bud]
        ax.plot(bud * 100, rec, color=COL[f], label=f)
    ax.plot([0, 30], [0, 0.3], "k:", lw=1, label="random")
    ax.set_xlabel("alert budget: % of eligible nodes flagged per prediction day"); ax.set_ylabel("recall"); ax.set_title(f"Recall vs alert budget (test, H={H})"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/p3_recall_vs_budget.png", dpi=110); plt.close(fig)

# lead-time distribution (H=60 selected, val-frozen threshold)
fig, ax = plt.subplots(figsize=(8, 4.3))
for sp in ("test", "test_ood_signal"):
    L = np.array([x for x in M["eval"][sp]["lead_values_H60"] if x is not None])
    ax.hist(L, bins=np.arange(0, 64, 7), alpha=0.5, label=f"{sp}: {len(L)} warned of {len(M['eval'][sp]['lead_values_H60'])} onsets")
ax.set_xlabel("days between first alarm and onset"); ax.set_ylabel("onsets"); ax.set_title("Warning lead time (H=60 model, 5-per-100 threshold frozen on val)"); ax.legend()
fig.tight_layout(); fig.savefig(f"{FIG}/p3_lead_time.png", dpi=110); plt.close(fig)
print("figures written")
