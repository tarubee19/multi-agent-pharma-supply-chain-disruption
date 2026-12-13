"""Figures from saved result CSVs only."""
import os, sys
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
d = pd.read_csv(P + "/results/robustness/e7_availability.csv"); g = d.groupby(["H", "q", "model"]).log_loss.mean().reset_index()
col = {"A": "#c0392b", "E_single_agent": "#e67e22", "A_aug": "#2c7fb8", "D": "#1b7837", "C3_gbm": "#7b3294", "C1_mean": "#999999"}
lab = {"A": "A centralised (clean-trained)", "E_single_agent": "E one all-info agent", "A_aug": "A_aug centralised (failure-trained)", "D": "D coordinated agents", "C3_gbm": "C3 late-fusion GBM", "C1_mean": "C1 mean-logit"}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
for a, H in zip(ax, (7, 14, 30, 60)):
    for m, c in col.items():
        s = g[(g.H == H) & (g.model == m)].sort_values("q"); base = s[s.q == 0].log_loss.iloc[0]
        a.plot(s.q, s.log_loss - g[(g.H == H) & (g.model == "A") & (g.q == 0)].log_loss.iloc[0], "-o", ms=3, color=c, label=lab[m])
    a.set_title(f"H = {H} d"); a.set_xlabel("fraction of specialists unavailable (per network)"); a.grid(alpha=.3)
ax[0].set_ylabel("log loss minus clean centralised model (lower is better)"); ax[0].legend(fontsize=6.5, frameon=False)
plt.suptitle("E7: test log loss when specialists are unavailable (mean of 3 availability seeds)", fontsize=10); plt.tight_layout()
plt.savefig(P + "/figures/e7_availability.png", dpi=160); plt.savefig(P + "/paper/figures/e7_availability.png", dpi=160)
o = pd.read_csv(P + "/results/architectures/arch_metrics.csv"); t = o[(o.split == "test") & o.model.isin(["A", "D", "E_single_agent", "C3_gbm", "C2_lr", "C1_mean"])]
fig, ax = plt.subplots(figsize=(6.5, 3.6)); w = .13
for i, m in enumerate(["A", "E_single_agent", "D", "C3_gbm", "C2_lr", "C1_mean"]):
    s = t[t.model == m].sort_values("H"); base = t[(t.model == "A")].sort_values("H").log_loss.to_numpy()
    ax.bar([x + (i - 2.5) * w for x in range(4)], (s.log_loss.to_numpy() - base) / base * 100, w, label=lab.get(m, m), color=col.get(m, "#555"))
ax.set_xticks(range(4)); ax.set_xticklabels([f"H={h}" for h in (7, 14, 30, 60)]); ax.set_ylabel("% log loss vs centralised A"); ax.legend(fontsize=6.5, frameon=False)
ax.set_title("Clean data, full availability (test)", fontsize=9); ax.grid(axis="y", alpha=.3); plt.tight_layout()
plt.savefig(P + "/figures/clean_comparison.png", dpi=160); plt.savefig(P + "/paper/figures/clean_comparison.png", dpi=160)
