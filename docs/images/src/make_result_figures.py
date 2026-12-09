"""Draws the three result charts used in the README from committed result files.
Run from the repository root:  python docs/images/src/make_result_figures.py"""
import csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Inter", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, ORANGE, GREEN, RED = "#2F6FD6", "#9AA5B1", "#D9822B", "#2E9E57", "#D64545"
OUT = "docs/images/"

# 1. Forecasting skill by horizon (Phase 3 test metrics from the committed table)
rows = [r for r in csv.reader(open("results/v7r/fusion/test_table.csv"))][1:]
p3 = {int(r[0]): r for r in rows if r[1] == "phase3"}
H = [7, 14, 30, 60]
auroc = [float(p3[h][3]) for h in H]
auprc = [float(p3[h][4]) for h in H]
base = [0.009, 0.019, 0.040, 0.079]          # base rates, Phase 3 report
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = range(4)
ax[0].bar(x, auroc, color=BLUE, width=0.55)
ax[0].axhline(0.5, color=GREY, ls="--"); pass
for i, v in enumerate(auroc): ax[0].text(i, v + 0.008, f"{v:.3f}", ha="center")
ax[0].set_ylim(0.4, 0.8); ax[0].set_xticks(list(x), [f"{h} days" for h in H]); ax[0].set_title("AUROC (dashed line = chance, 0.5)")
w = 0.36
ax[1].bar([i - w/2 for i in x], auprc, w, color=BLUE, label="Phase 3 model")
ax[1].bar([i + w/2 for i in x], base, w, color=GREY, label="base-rate benchmark")
for i, (a, b) in enumerate(zip(auprc, base)):
    ax[1].text(i - w/2, a + 0.004, f"{a:.3f}", ha="center", fontsize=9); ax[1].text(i + w/2, b + 0.004, f"{b:.3f}", ha="center", fontsize=9)
ax[1].set_xticks(list(x), [f"{h} days" for h in H]); ax[1].set_title("AUPRC vs base-rate benchmark"); ax[1].legend(frameon=False)
fig.suptitle("Phase 3 risk forecasting on held-out test networks", fontweight="bold"); fig.tight_layout()
fig.savefig(OUT + "result_forecasting.png", dpi=170); plt.close(fig)

# 2. Recovery plan vs physical execution (fresh test networks 30-59)
g = json.load(open("results/v7r/gap/test_fresh_summary.json"))
keys = [("old_diag", "Earlier optimiser\nrealistic inputs"), ("old_controlled", "Earlier optimiser\ntrue conditions"),
        ("new_diag", "Recovery optimiser\nrealistic inputs"), ("new_controlled", "Recovery optimiser\ntrue conditions")]
vals = [g[k]["ratio_exec_to_plan8"] for k, _ in keys]
fig, ax = plt.subplots(figsize=(8.5, 4))
cols = [GREY, GREY, BLUE, BLUE]
ax.bar(range(4), vals, color=cols, width=0.6)
ax.axhline(1, color=GREEN, ls="--"); ax.text(3.45, 1.35, "1.0 = plan matches execution", ha="right", color=GREEN, fontsize=9)
for i, v in enumerate(vals): ax.text(i, v * 1.05, f"{v:.2f}×", ha="center", fontweight="bold")
ax.set_yscale("log"); ax.set_ylim(0.6, 40); ax.set_xticks(range(4), [l for _, l in keys], fontsize=9)
ax.set_ylabel("executed ÷ planned shortages (log scale)")
ax.set_title("Do recovery plans match what physically happens?  (39 fresh test cases)", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT + "result_plan_vs_execution.png", dpi=170); plt.close(fig)

# 3. Preparedness: cost vs shortages for three simulated human policies
w = json.load(open("results/v7r/workflows/summary.json"))["outcomes"]
m = w["M0_default"]
pol = [("R_none", "Reject all\n(no preparation)"), ("R_high_risk", "Accept\nhigh-risk"), ("R_all", "Accept all")]
cost = [100 * (w[k]["total"] / m["total"] - 1) for k, _ in pol]
unmet = [100 * (w[k]["unmet_units"] / m["unmet_units"] - 1) for k, _ in pol]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].bar(range(3), cost, color=[GREY, ORANGE, ORANGE], width=0.55)
for i, v in enumerate(cost): ax[0].text(i, v + (1.5 if v >= 0 else -4), f"{v:+.1f}%", ha="center", fontweight="bold")
ax[0].axhline(0, color="#52606D", lw=1); ax[0].set_xticks(range(3), [l for _, l in pol], fontsize=9); ax[0].set_ylim(-8, 42)
ax[0].set_title("Total cost vs default buyer")
ax[1].bar(range(3), unmet, color=[GREY, GREEN, GREEN], width=0.55)
for i, v in enumerate(unmet): ax[1].text(i, v - 0.45, f"{v:+.1f}%", ha="center", va="top", fontweight="bold")
ax[1].axhline(0, color="#52606D", lw=1); ax[1].set_xticks(range(3), [l for _, l in pol], fontsize=9); ax[1].set_ylim(-4, 1)
ax[1].set_title("Unmet demand vs default buyer")
fig.suptitle("Simulated human preparedness policies (12 cases, 26 weeks)", fontweight="bold"); fig.tight_layout()
fig.savefig(OUT + "result_preparedness.png", dpi=170); plt.close(fig)
print("ok")
