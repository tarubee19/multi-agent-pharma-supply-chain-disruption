"""Phase 4 figures (figures/v2/p4_*.png) from results/v2/phase4/*."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = "results/v2/phase4"; FIG = "figures/v2"; os.makedirs(FIG, exist_ok=True)
I = json.load(open(f"{D}/impact_metrics.json")); S = json.load(open(f"{D}/scenario_metrics.json"))
Z = np.load(f"{D}/impact_test_draws.npz", allow_pickle=True)
TY = ["quality_failure", "regulatory_action", "api_shortage", "natural_disaster", "logistics_disruption"]
COL = {"historical": "#1f77b4", "joint": "#d62728", "independent": "#2ca02c", "mean": "#7f7f7f", "truth": "black"}

# 1 event-type calibration (one-vs-rest, test)
sel = I["type"]["selected"]; rel = I["type"]["test"][sel]["reliability_ovr"]
fig, axs = plt.subplots(1, len(rel), figsize=(4 * len(rel), 3.8))
for ax, (k, pts) in zip(axs, rel.items()):
    ax.plot([p["mean_p"] for p in pts], [p["obs"] for p in pts], "o-"); ax.plot([0, 1], [0, 1], "k:")
    ax.set_title(f"{k}\n(test, {sel})", fontsize=9); ax.set_xlabel("predicted P(type | onset)"); ax.set_ylabel("observed share")
fig.tight_layout(); fig.savefig(f"{FIG}/p4_type_calibration.png", dpi=110); plt.close(fig)

# 2-4 severity / duration / capacity-loss distributions (test truth vs sampled draws)
ys, yd, ty = Z["y_sev"], Z["y_ldur"], Z["types"]
for name, yv, key, xl, fn in (("severity", ys, "sev", "simulator severity (= capacity loss)", "p4_severity_distributions"),
                              ("duration", yd, "ldur", "duration (days, log scale)", "p4_duration_distributions")):
    fig, axs = plt.subplots(1, 5, figsize=(22, 3.8))
    for ax, k in zip(axs, TY):
        m = ty == k
        bins = np.linspace(min(yv[m].min(), 0), yv[m].max(), 30) if name == "severity" else np.linspace(yv[m].min(), yv[m].max(), 30)
        ax.hist(yv[m], bins=bins, density=True, histtype="stepfilled", alpha=0.25, color="k", label="held-out truth")
        for meth in ("historical", "joint", "mean"):
            ax.hist(Z[f"{meth}_{key}"][m].ravel(), bins=bins, density=True, histtype="step", lw=1.6, color=COL[meth], label=meth)
        ax.set_title(k); ax.set_xlabel(xl)
        if name == "duration":
            tk = np.log([7, 30, 90, 365]); ax.set_xticks(tk[(tk >= bins[0]) & (tk <= bins[-1])], [str(int(round(np.exp(x)))) for x in tk[(tk >= bins[0]) & (tk <= bins[-1])]])
    axs[0].legend(fontsize=7); fig.suptitle(f"{name}: test truth vs sampled conditional distributions (300 draws per onset)")
    fig.tight_layout(); fig.savefig(f"{FIG}/{fn}.png", dpi=110); plt.close(fig)
fig, axs = plt.subplots(1, 5, figsize=(22, 3.8))
for ax, k in zip(axs, TY):
    m = ty == k
    x = np.sort(ys[m]); ax.plot(x, np.linspace(0, 1, len(x)), "k", lw=2, label="truth")
    for meth in ("historical", "joint", "independent"):
        d = np.sort(Z[f"{meth}_sev"][m].ravel()); ax.plot(d, np.linspace(0, 1, len(d)), color=COL[meth], label=meth)
    ax.set_title(k + (" (transit loss)" if k == "logistics_disruption" else " (1 - capacity floor)"), fontsize=9); ax.set_xlabel("capacity loss")
axs[0].legend(fontsize=7); fig.suptitle("Capacity-loss CDFs on test: truth vs generated")
fig.tight_layout(); fig.savefig(f"{FIG}/p4_capacity_loss_cdf.png", dpi=110); plt.close(fig)

# 5 predicted vs observed downstream impact (event level, joint sampler with true type and onset)
dd = pd.read_parquet(f"{D}/downstream_event_level.parquet")
fig, axs = plt.subplots(1, 4, figsize=(20, 4.2))
for ax, m in zip(axs, ["unmet_frac", "shortage_product_days", "products_short", "max_inventory_depletion"]):
    ax.errorbar(dd[f"true_{m}"], dd[f"joint_med_{m}"], yerr=[dd[f"joint_med_{m}"] - dd[f"joint_q10_{m}"], dd[f"joint_q90_{m}"] - dd[f"joint_med_{m}"]],
                fmt="o", ms=3, alpha=0.4, elinewidth=0.6)
    lim = max(dd[f"true_{m}"].max(), dd[f"joint_q90_{m}"].max()) * 1.05 + 1e-9
    ax.plot([0, lim], [0, lim], "k:"); ax.set_xlabel(f"simulated with TRUE parameters: {m}"); ax.set_ylabel("predicted median (10-90%)")
    ax.set_title(f"80% coverage {I['downstream_event_level']['by_method']['joint'][m]['coverage']['0.8']:.2f}")
fig.suptitle(f"Event-level downstream impact through the v1 simulator ({I['downstream_event_level']['n_events']} test onsets, type & onset known)")
fig.tight_layout(); fig.savefig(f"{FIG}/p4_predicted_vs_observed_impact.png", dpi=110); plt.close(fig)

# 6 interval coverage summary
fig, ax = plt.subplots(figsize=(13, 4.5))
rows = []
for meth in ("historical", "joint", "independent"):
    for nm, key in (("severity", "severity"), ("log-duration", "duration")):
        c = I["impact"]["test"][meth][key]["coverage"]; rows.append((f"{nm}\n{meth}", c))
for m in ("unmet_frac", "products_short"):
    rows.append((f"downstream {m}\njoint (event)", I["downstream_event_level"]["by_method"]["joint"][m]["coverage"]))
for q in ("n_events", "unmet_frac", "shortage_product_days"):
    rows.append((f"scenario {q}\n(net-day)", S["main_test"][q]["coverage"]))
x = np.arange(len(rows))
for j, lv in enumerate(("0.5", "0.8", "0.95")):
    ax.bar(x + (j - 1) * 0.27, [r[1][lv] for r in rows], 0.27, label=f"{lv} interval")
    ax.hlines(float(lv), -0.5, len(rows) - 0.5, colors=f"C{j}", linestyles=":")
ax.set_xticks(x, [r[0] for r in rows], fontsize=7); ax.set_ylabel("empirical coverage (test)"); ax.legend(fontsize=8); ax.set_title("Prediction-interval coverage (dotted = nominal)")
fig.tight_layout(); fig.savefig(f"{FIG}/p4_interval_coverage.png", dpi=110); plt.close(fig)

# 7 onset timing, 8 correlated events
m = S["main_test"]
fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
lab = ["1-7", "8-14", "15-30", "31-60"]
axs[0].bar(np.arange(4) - 0.2, m["onset_timing"]["pred_share"], 0.4, label="scenarios (weighted)"); axs[0].bar(np.arange(4) + 0.2, m["onset_timing"]["real_share"], 0.4, label="realised")
axs[0].set_xticks(range(4), lab); axs[0].set_xlabel("days after prediction day"); axs[0].set_title("Onset timing (test)"); axs[0].legend()
ab = S["ablations_test_subset"]
names = ["selected", "no_correlation"]
axs[1].bar(range(3), [ab["selected"]["regional_cofailure"]["pred"], ab["no_correlation"]["regional_cofailure"]["pred"], ab["selected"]["regional_cofailure"]["real"]],
           color=["#d62728", "#7f7f7f", "k"])
axs[1].set_xticks(range(3), ["with shared roots", "independent nodes", "realised"]); axs[1].set_title("P(>=2 onsets in one region within 60 d)")
types = list(m["types"]["pred_expected"])
axs[2].bar(np.arange(len(types)) - 0.2, [m["types"]["pred_expected"][k] for k in types], 0.4, label="expected (scenarios)")
axs[2].bar(np.arange(len(types)) + 0.2, [m["types"]["realised"][k] for k in types], 0.4, label="realised")
axs[2].set_xticks(range(len(types)), [k.replace("_", "\n") for k in types], fontsize=7); axs[2].set_title("Onsets by type (sum over 200 test net-days)"); axs[2].legend()
fig.tight_layout(); fig.savefig(f"{FIG}/p4_timing_correlation_types.png", dpi=110); plt.close(fig)

# 9 downstream product impact + 10 tail risk
raw = pd.read_parquet(f"{D}/scenario_netdays.parquet")
fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
for ax, q in zip(axs, ["products_short", "shortage_product_days", "unmet_frac"]):
    pq = m[q]["pooled_quantiles"]
    ps = [float(k) for k in pq]
    ax.plot(ps, [pq[k]["pred"] for k in pq], "o-", label="scenario mixture"); ax.plot(ps, [pq[k]["real"] for k in pq], "s--k", label="realised")
    ax.set_title(f"{q}: pooled quantiles (test)\nCVaR90 pred {m[q]['cvar90']['pred']:.3g} vs real {m[q]['cvar90']['real']:.3g}", fontsize=9)
    ax.set_xlabel("quantile"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/p4_product_impact_and_tail.png", dpi=110); plt.close(fig)

# 11 probability-shift sensitivity
vs = ["scale_0.7", "selected", "scale_1.5", "severe_regime", "noisy_regime", "G_historical_risk", "oracle_occurrence"]
fig, axs = plt.subplots(1, 3, figsize=(18, 4.2))
for ax, (q, lab_) in zip(axs, [("n_events", "expected onsets per net-day"), ("unmet_frac", "expected incremental unmet fraction"), ("shortage_product_days", "CVaR90 shortage product-days")]):
    if q == "shortage_product_days":
        vals = [ab[v][q]["cvar90"]["pred"] for v in vs]; real = ab["selected"][q]["cvar90"]["real"]
    else:
        vals = [ab[v][q]["mean_pred"] for v in vs]; real = ab["selected"][q]["mean_real"]
    ax.bar(range(len(vs)), vals, color=["#9ecae1", "#d62728", "#3182bd", "#fd8d3c", "#a1d99b", "#bdbdbd", "#636363"])
    ax.axhline(real, color="k", ls="--", label="realised"); ax.set_xticks(range(len(vs)), [v.replace("_", "\n") for v in vs], fontsize=7); ax.set_title(lab_); ax.legend()
fig.suptitle("Probability-mode sensitivity (60 test net-days; identical networks and seeds)")
fig.tight_layout(); fig.savefig(f"{FIG}/p4_probability_sensitivity.png", dpi=110); plt.close(fig)
print("figures written")
