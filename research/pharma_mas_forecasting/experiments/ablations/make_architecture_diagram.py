"""Architecture diagram for the paper (figures/architecture.png)."""
import os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
fig, ax = plt.subplots(figsize=(13, 7.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis("off")
def box(x, y, w, h, t, fc="#eef3f8", ec="#34495e", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.1))
ax.text(0.1, 6.95, "D: coordinated multi-agent architecture (proposed) and its matched comparators", fontsize=11, weight="bold")
feeds = ["Weather", "Logistics", "Operations", "Regulatory", "Financial", "Network"]
ax.text(0.1, 6.5, "As-of data feeds (partial observability; a feed may be unavailable, stale or corrupted)", fontsize=8.5, style="italic")
for i, f in enumerate(feeds):
    y = 5.55 - i * 0.82
    box(0.1, y, 1.5, 0.6, f + "\nfeed", fc="#fdf2e0")
    box(2.0, y, 2.5, 0.6, f"{f} specialist\n(own columns; basic+deep; OOF)", fc="#e3f1e6", fs=7.5)
    arrow(1.6, y + 0.3, 2.0, y + 0.3); arrow(4.5, y + 0.3, 5.0, 3.0 + (2.5 - i) * 0.12)
box(5.0, 1.55, 2.9, 2.9, "COORDINATOR\n(emits features, never probabilities)\n\n• corroboration across feeds\n• 5 rule-based contradiction flags\n• staleness\n• missingness / availability mask\n• follow-up budget b\n   (deep-view requests)", fc="#fbe9e7", fs=8)
box(8.3, 2.35, 1.8, 1.3, "Meta-model\n(GBM; trained with\navailability augmentation\nq ∈ {0, .2, .4})", fc="#e8eaf6", fs=8)
box(10.6, 2.35, 2.2, 1.3, "Calibrated risk\nP(onset in (t, t+H])\n+ provenance record\n(per-feed finding,\nstaleness, flags)", fc="#fffde7", fs=8)
arrow(7.9, 3.0, 8.3, 3.0); arrow(10.1, 3.0, 10.6, 3.0)
ax.text(5.0, 1.0, "Validation split only: follow-up budget,\nPlatt-vs-raw calibration, alert threshold.\nTest and holdout are never used for fitting.", fontsize=7.5, style="italic", va="top")
ax.text(8.2, 6.6, "Matched comparators (same information)", fontsize=9.5, weight="bold")
box(8.2, 5.45, 4.6, 0.85, "A / A_aug: centralised LightGBM on all 150 columns\n(A clean-trained, A_aug failure-trained)", fc="#e0f2f1", fs=8)
box(8.2, 4.1, 4.6, 1.1, "E / E_aug: ONE agent sees all columns (basic+deep, OOF)\n+ global evidence features + same meta family\n(E clean-trained, E_aug failure-trained)", fc="#e0f2f1", fs=8)
box(8.2, 0.5, 4.6, 1.2, "F (C3): late fusion of independent specialists\nwith availability flags (missingness-aware, no coordinator)\nC1: mean-logit fusion", fc="#e0f2f1", fs=8)
box(0.1, 0.1, 4.3, 0.55, "Excluded by design: LLM coordinator (E6), extra agents", fc="#f5f5f5", fs=8)
plt.savefig(os.path.join(PKG, "figures", "architecture.png"), dpi=170, bbox_inches="tight"); plt.savefig(os.path.join(PKG, "paper", "figures", "architecture.png"), dpi=170, bbox_inches="tight")
