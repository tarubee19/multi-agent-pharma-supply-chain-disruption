"""Paper figures from the result files (static PNGs). Blue = proposed system, orange = paper baseline, grey = others."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREY, TEXT, SUB = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True})
os.makedirs("figures", exist_ok=True)


def fig_ablation():
    s = json.load(open("results/exp345_test_summary.json"))
    names = [k for k in s if k[:2] in ("A.", "B.", "C.", "D.", "E.", "F.", "G.", "H.")] + ["Oracle (perfect information)"]
    vals = [100 * (1 - s[k]["cost_vs_no_action"]) for k in names]
    cols = [ORANGE] + [GREY] * (len(names) - 3) + [BLUE, "#cfcfcf"]   # A orange, B..G grey, H (full) blue, oracle light
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.4, yi, f"{v:.1f}%", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, color=TEXT)
    ax.set_xlabel("Avoidable cost removed vs. taking no action (%)")
    ax.set_title("Ablation on the test split (1,235 disruptions)", loc="left", color=TEXT)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig("figures/fig_ablation.png", dpi=200); plt.close(fig)


def fig_detection():
    r = json.load(open("results/exp1_early_warning.json"))
    sp = ["test", "test_ood_severe", "test_ood_network", "test_ood_noise"]
    lab = ["iid test", "OOD severe", "OOD network", "OOD noise"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(sp)); w = 0.36
    for ax, key, title in [(axs[0], "median_delay", "Median detection delay after onset (days, lower is better)"),
                           (axs[1], "false_alarms_per_link_year", "False alarms per supplier-year (lower is better)")]:
        a = [r[s]["link"]["piml_residual"][key] for s in sp]; b = [r[s]["link"]["agent1_signals+alerts"][key] for s in sp]
        ax.bar(x - w / 2 - 0.01, a, w, color=ORANGE, label="Paper: PIML detection")
        ax.bar(x + w / 2 + 0.01, b, w, color=BLUE, label="Early Warning Agent")
        off = 0.015 * max(a + b)
        fmt = (lambda v: f"{v:.0f}") if key == "median_delay" else (lambda v: f"{v:.2f}")
        for xi, (va, vb) in enumerate(zip(a, b)):
            ax.text(xi - w / 2, max(va, 0) + off, fmt(va), ha="center", va="bottom", fontsize=8, color=TEXT)
            ax.text(xi + w / 2, max(vb, 0) + off, fmt(vb), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        ax.grid(axis="x", visible=False)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/fig_early_warning.png", dpi=200); plt.close(fig)


def fig_piml():
    r = json.load(open("results/exp2_piml_diagnosis.json"))
    sp = ["test", "test_ood_severe", "test_ood_noise"]; lab = ["iid test", "OOD severe", "OOD noise"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(sp)); w = 0.36
    for ax, key, title in [(axs[0], "onset_medAE", "Median onset error (days)"), (axs[1], "PCR", "Physical consistency rate")]:
        a = [r[s]["thr"][key] for s in sp]; b = [r[s]["piml"][key] for s in sp]
        ax.bar(x - w / 2 - 0.01, a, w, color=GREY, label="Data-driven change-point")
        ax.bar(x + w / 2 + 0.01, b, w, color=BLUE, label="PIML (Agent 2)")
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        ax.grid(axis="x", visible=False)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/fig_piml_diagnosis.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    fig_piml(); fig_detection(); fig_ablation()
    print("figures written")
