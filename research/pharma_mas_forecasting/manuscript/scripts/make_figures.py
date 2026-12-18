"""Generate manuscript Figures 1-6 (PDF + PNG) from stored artifacts.   python manuscript/scripts/make_figures.py"""
import os, sys, json
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap

FIG = os.path.join(MS, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42, "figure.dpi": 150, "mathtext.fontset": "dejavuserif"})
def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)

MOD5 = ["clean", "fixed_individual", "random_individual", "A_S_aug", "E_S_aug"]

# ---------------------------------------------------------------- Figure 1: framework
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 4.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
    def box(x, y, w, h, txt, fc="#f2f2f2", ec="#444", fs=6.8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.2)
    def arr(x1, y1, x2, y2, c="#333", ls="-", lw=0.9): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0))
    def line(xs, ys, c="#333", ls="-", lw=0.9): ax.plot(xs, ys, color=c, ls=ls, lw=lw, solid_capstyle="butt")
    box(1, 48, 17, 12, "As-of feature table\n$x_{n,t}$: 150 columns,\n6 feeds", fc="#e8eef7")
    box(24, 48, 22, 12, "Training-time information\nmasking $\\tilde{x}=M(x;\\rho)$\nhidden units $\\to$ NaN", fc="#fff2cc", ec="#b8860b")
    arr(18.2, 54, 23.8, 54)
    ax.text(9.5, 46.3, "(clean-trained baselines\nskip masking)", ha="center", va="top", fontsize=5.6, style="italic", color="#444")
    box(58, 48, 41, 12, "Test-time information failures (frozen models)\nwithin-feed masks, feed outages, correlated group failure,\nstale snapshots, systematic bias, reading noise", fc="#f4e1e1", ec="#a33", fs=6.2)
    # shared input bar
    line([35, 35], [47.8, 44.6], c="#b8860b"); line([78, 78], [47.8, 44.6], c="#a33", ls="--"); line([20, 78], [44.6, 44.6], c="#333")
    ax.text(56.5, 45.2, "model inputs: masked (training) or degraded (test)", ha="center", va="bottom", fontsize=5.8, style="italic")
    # team
    ax.add_patch(Rectangle((1, 14), 52, 28.5, fc="none", ec="#0072b2", lw=0.9, ls="--")); ax.text(27, 39.5, "Multi-agent team: specialists + coordinator", ha="center", fontsize=7, color="#0072b2", fontweight="bold")
    for i, nm in enumerate(["weather", "logistics", "operations", "regulatory", "financial", "network"]):
        r, c = divmod(i, 3); box(3 + c * 16.8, 29.5 - r * 5.6, 15, 4.4, nm, fc="#dbe9f6", fs=6.4)
    box(3, 17, 48.4, 5.4, "Coordinator (rules) + GBM meta-model", fc="#cfe2f3", fs=6.5)
    ax.text(27, 15.0, "specialists see their own columns only", ha="center", fontsize=5.5, style="italic")
    arr(20, 44.6, 20, 42.7)
    # centralised
    ax.add_patch(Rectangle((58, 14), 41, 28.5, fc="none", ec="#009e73", lw=0.9, ls="--")); ax.text(78.5, 39.5, "Matched centralised models", ha="center", fontsize=7, color="#009e73", fontweight="bold")
    box(60, 20, 17.5, 14, "A$_S$-aug\none GBM on all\n150 columns", fc="#d9f0e6", fs=6.4); box(80, 20, 17.5, 14, "E$_S$-aug\nsingle agent +\nmeta-model", fc="#d9f0e6", fs=6.4)
    ax.text(78.5, 16.2, "same masked training stack as the team", ha="center", fontsize=5.6, style="italic")
    arr(78, 44.6, 78, 42.7)
    # output
    line([27, 27], [14, 11.8]); line([78.5, 78.5], [14, 11.8]); line([27, 78.5], [11.8, 11.8]); arr(52.5, 11.8, 52.5, 9.4)
    box(34, 2, 37, 7.4, "Disruption forecast $\\hat{p}_H(n,t)$, $H\\in\\{7,14,30,60\\}$ days\nscored by log loss, AUROC, Brier score, calibration", fc="#e2f0d9", fs=6.5)
    save(fig, "fig1_framework")

# ---------------------------------------------------------------- Figure 2: masking illustration
def fig2():
    from research.pharma_mas_forecasting.PLAN_B.training import masking as K
    from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
    import research.pharma_mas_forecasting.src.adapters.mapsc_adapter as A
    # training masks for the operations specialist (12 signal units), 36 networks, using the implemented operator
    X = pd.read_parquet(os.path.join(PKG, "data", "g2", "val.parquet")); cols = A.feature_cols(X)
    G = {s: [c for c in cols] for s in ["all"]}
    ops_units = K.units([c for c in cols if c.split("__")[0] in {"otif_rate", "fulfil_cv", "responsiveness_days", "utilisation", "batch_reject_rate", "deviations", "open_investigations", "release_delay_days", "al_qdev", "al_planned", "al_allocation", "al_eventrep"}])
    nu = len(ops_units); nn = 36
    clean = np.zeros((nn, nu), bool)
    fixed = K.draw_hidden(nn, nu, K.n_hide(0.5, nu), 7)                                     # S-fixed: f = 0.5 -> 6 of 12 units
    sev = K.random_severities(nn, 11, grid=(0.0, 0.25, 0.5, 0.75)); rand = K.draw_hidden(nn, nu, np.array([K.n_hide(x, nu) for x in sev]), 11)   # S-random (R2-type draw)
    # evaluation degradations on the OOD split (implemented transforms)
    D = pd.read_parquet(os.path.join(OOD, "..", "data", "planb_ood.parquet")); ocols = A.feature_cols(D); first = D.scenario_id.unique()[:nn]; Dn = D[D.scenario_id.isin(first)].reset_index(drop=True)
    _, corr = T.corr_failure(Dn, ocols, 0.4, 5); _, stl = T.stale(Dn, ocols, 0.5, 2, 5)
    dyn = T.dynamic_units(ocols); groups = T.all_groups(ocols); gorder = list(groups)
    cmap = ListedColormap(["#f7f7f7", "#c0392b"])
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.5), gridspec_kw=dict(hspace=0.75, wspace=0.32))
    ticks = [0, 12, 24, 35]; tl = [1, 13, 25, 36]
    for ax, M, t in zip(axs[0], (clean, fixed, rand), ("(a) Clean training", "(b) S-fixed ($f=0.5$)", "(c) S-random ($f\\in\\{0,.25,.5,.75\\}$)")):
        ax.imshow(M.T, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1); ax.set_title(t); ax.set_xlabel("training network"); ax.set_xticks(ticks); ax.set_xticklabels(tl)
        ax.set_yticks(range(0, nu, 3)); ax.set_yticklabels(range(1, nu + 1, 3))
        if ax is axs[0, 0]: ax.set_ylabel("signal unit\n(operations specialist)")
    ax = axs[1, 0]; ax.imshow(corr[gorder].to_numpy().T, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1); ax.set_yticks(range(len(gorder))); ax.set_yticklabels([g.replace("_", " ") for g in gorder], fontsize=6)
    ax.set_title("(d) Group failure ($q=0.4$)"); ax.set_xlabel("evaluation network"); ax.set_xticks(ticks); ax.set_xticklabels(tl)
    ax = axs[1, 1]; ax.imshow(stl.to_numpy().T, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1); ax.set_title("(e) Stale units (50%, 28 days)"); ax.set_xlabel("evaluation network")
    ax.set_yticks([0, 10, 20, 30]); ax.set_yticklabels([1, 11, 21, 31]); ax.set_ylabel("dynamic signal unit"); ax.set_xticks(ticks); ax.set_xticklabels(tl)
    ax = axs[1, 2]; ax.axis("off"); ax.set_title("(f) Value corruption (no masking)", loc="left")
    ax.text(0.0, 0.88, "Bias on 10 signals (level statistics):\n$\\tilde{x}=(1-b)\\,x$, $b\\in\\{0.15,0.30,0.50\\}$\n(OTIF: $\\tilde{x}=b+(1-b)x$)", fontsize=6.8, va="top", linespacing=1.35)
    ax.text(0.0, 0.42, "Noise on 8 signals (latest reading):\n$\\tilde{x}=\\mathrm{clip}(x+k\\sigma\\varepsilon)$,\n$k\\in\\{0.25,0.5,1\\}$, $\\varepsilon\\sim N(0,1)$", fontsize=6.8, va="top", linespacing=1.35)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc="#f7f7f7", ec="#999", label="unit observed"), Patch(fc="#c0392b", label="unit hidden (NaN)  or  replaced by an earlier snapshot")], loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.text(-0.03, 0.74, "TRAINING", rotation=90, fontsize=7.5, fontweight="bold", va="center", color="#555"); fig.text(-0.03, 0.30, "EVALUATION", rotation=90, fontsize=7.5, fontweight="bold", va="center", color="#555")
    save(fig, "fig2_masking_illustration")
    return dict(frac_fixed=float(fixed.mean()), frac_random=float(rand.mean()), n_units=int(nu))

# ---------------------------------------------------------------- Figure 3: confirmation
def fig3():
    SC = load_conf(); bt = Boot(SC, CONF_SCEN, MOD5)
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.55))
    def lines(ax, scen, xs, xlabel, title):
        for m in MOD5[1:]:
            pts = [bt.diff(m, "clean", s) for s in scen]
            y = np.array([p["diff"] for p in pts]); lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts])
            off = (MOD5.index(m) - 2.5) * 0.9
            ax.errorbar(np.array(xs) + off, y, yerr=[y - lo, hi - y], color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, lw=1.0, elinewidth=0.7, capsize=1.5, label=SHORT[m])
        ax.axhline(0, color=COL["clean"], lw=0.8); ax.axhspan(-DELTA_RETRO, DELTA_RETRO, color="#bbbbbb", alpha=0.22, lw=0)
        ax.set_xlabel(xlabel); ax.set_title(title); ax.set_xticks(xs)
    lines(axs[0], ["avail100", "deg25", "deg50", "deg75"], [0, 25, 50, 75], "within-feed units hidden (%)", "(a) Within-feed degradation"); axs[0].set_ylabel("log loss $-$ clean-trained team\n(negative = better)")
    lines(axs[1], ["avail100", "avail75", "avail50", "avail25"], [0, 25, 50, 75], "feeds unavailable (%)", "(b) Feed outage")
    ax = axs[2]; grp = [("within_feed_degradation", "Within-\nfeed"), ("feed_outage", "Feed\noutage"), ("compound", "Com-\npound"), ("ALL", "All 10")]
    for j, (g, lab) in enumerate(grp):
        for m in MOD5[1:]:
            r = bt.diff(m, "clean", CONF_GROUPS[g]); off = (MOD5.index(m) - 2.5) * 0.17
            ax.errorbar(j + off, r["diff"], yerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], color=COL[m], marker=MK[m], ms=3.5, elinewidth=0.8, capsize=1.5, ls="none", label=SHORT[m] if j == 0 else None)
            ax.scatter(np.full(len(r["seed_diffs"]), j + off), r["seed_diffs"], s=4, color=COL[m], alpha=0.35, lw=0, zorder=1)
    ax.axhline(0, color=COL["clean"], lw=0.8); ax.axhspan(-DELTA_RETRO, DELTA_RETRO, color="#bbbbbb", alpha=0.22, lw=0)
    ax.set_xticks(range(len(grp))); ax.set_xticklabels([l for _, l in grp], fontsize=6.5); ax.set_title("(c) Scenario groups")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.text(0.5, -0.24, "Grey band: $\\pm\\delta_{\\mathrm{retro}}=0.00173$ (retrospective practical margin). Mean over horizons 7/14/30/60 and four seeds; 400 held-out networks.", ha="center", fontsize=6.5, style="italic")
    save(fig, "fig3_confirmation")

# ---------------------------------------------------------------- Figure 4: OOD correlated failure
def fig4():
    SC = load_ood(); sc = ["clean", "corr_q20", "corr_q40", "corr_q60"]; bt = Boot(SC, sc, MOD5); q = [0, 20, 40, 60]
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.8), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]
    for m in MOD5:
        mu = [bt.mean_ci(m, s)[0] for s in sc]; ax.plot(q, mu, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, lw=1.1, label=SHORT[m])
    ax.set_xlabel("probability of group failure $q$ (%)"); ax.set_ylabel("mean log loss"); ax.set_title("(a) Absolute log loss"); ax.set_xticks(q)
    ax = axs[1]
    for m in MOD5[1:]:
        pts = [bt.diff(m, "clean", s) for s in sc]; y = np.array([p["diff"] for p in pts]); lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts]); off = (MOD5.index(m) - 2.5) * 0.9
        ax.errorbar(np.array(q) + off, y, yerr=[y - lo, hi - y], color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, lw=1.0, elinewidth=0.7, capsize=1.5)
    ax.axhline(0, color=COL["clean"], lw=0.8); ax.axhspan(-DELTA_RETRO, DELTA_RETRO, color="#bbbbbb", alpha=0.22, lw=0)
    ax.axhline(-DELTA_G2, color="#777", lw=0.7, ls=":"); ax.text(-3, -DELTA_G2 + 0.0004, "$-\\delta_{G2}$", fontsize=6.5, va="bottom", color="#555")
    ax.set_xlabel("probability of group failure $q$ (%)"); ax.set_ylabel("log loss $-$ clean-trained team"); ax.set_title("(b) Paired difference (95% CI)"); ax.set_xticks(q)
    ax = axs[2]; mp = pd.read_csv(os.path.join(OOD, "ood_model_summary.csv"))
    for m in MOD5:
        v = [float(mp[(mp.model == m) & (mp.scenario == s)].auroc_H30.iloc[0]) for s in sc]; ax.plot(q, v, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, lw=1.1)
    ax.set_xlabel("probability of group failure $q$ (%)"); ax.set_ylabel("AUROC (H = 30)"); ax.set_title("(c) Discrimination"); ax.set_xticks(q)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.text(0.5, -0.24, "Grey band: $\\pm\\delta_{\\mathrm{retro}}$; dotted line: $-\\delta_{G2}=-0.0057$. New split of 400 networks, four seeds; $q=0$ is the unchanged input.", ha="center", fontsize=6.5, style="italic")
    save(fig, "fig4_ood_correlated")

# ---------------------------------------------------------------- Figure 5: mechanism comparison
def fig5():
    SC = load_ood(); from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
    scen = [s for s in T.SCENARIOS if s != "clean"]; bt = Boot(SC, T.SCENARIOS, ["clean", "random_individual", "A_S_aug", "A_aug"])
    order = [("corr", ["corr_q20", "corr_q40", "corr_q60"], "Correlated\ngroup failure"), ("stale", ["stale_p25_L28", "stale_p50_L14", "stale_p50_L28", "stale_p50_L56", "stale_p75_L28"], "Stale\ninformation"),
             ("bias", ["bias_b15", "bias_b30", "bias_b50"], "Systematic\nbias"), ("noise", ["noise_k25", "noise_k50", "noise_k100"], "Reading\nnoise")]
    lab = {"corr_q20": "q20", "corr_q40": "q40", "corr_q60": "q60", "stale_p25_L28": "25%,28d", "stale_p50_L14": "50%,14d", "stale_p50_L28": "50%,28d", "stale_p50_L56": "50%,56d", "stale_p75_L28": "75%,28d",
           "bias_b15": "b.15", "bias_b30": "b.30", "bias_b50": "b.50", "noise_k25": "k.25", "noise_k50": "k.50", "noise_k100": "k1.0"}
    fig, axs = plt.subplots(2, 1, figsize=(7.3, 4.6), sharex=True, gridspec_kw=dict(hspace=0.12))
    xs = {}; x = 0; ticks = []; seps = []
    for mech, lst, _ in order:
        for s in lst: xs[s] = x; ticks.append((x, lab[s])); x += 1
        seps.append(x - 0.5); x += 0.8
    ax = axs[0]
    for m, off in (("clean", -0.15), ("random_individual", 0.15)):
        y = [bt.diff(m, m, s)["diff"] for s in scen]       # placeholder zeros
        yy = [float(bt.point(m, s).mean() - bt.point(m, "clean").mean()) for s in scen]
        ax.scatter([xs[s] + off for s in scen], yy, color=COL[m], marker=MK[m], s=14, label=SHORT[m], zorder=3)
    ax.set_ylabel("increase in log loss relative\nto the model's own clean-input loss"); ax.set_title("(a) Damage caused by each information failure", pad=20); ax.legend(frameon=False, loc="upper right", ncol=1)
    ax = axs[1]
    for m, b, off, nm in (("random_individual", "clean", -0.2, "S-random team $-$ clean-trained team"), ("A_S_aug", "A_aug", 0.2, "A$_S$-aug $-$ A-aug (centralised: unit masking effect)")):
        pts = [bt.diff(m, b, s) for s in scen]; y = np.array([p["diff"] for p in pts]); lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts]); c = COL[m]
        ax.errorbar([xs[s] + off for s in scen], y, yerr=[y - lo, hi - y], color=c, marker=MK[m], ms=3.5, ls="none", elinewidth=0.8, capsize=1.5, label=nm)
    ax.axhline(0, color="#333", lw=0.8); ax.axhspan(-DELTA_RETRO, DELTA_RETRO, color="#bbbbbb", alpha=0.22, lw=0); ax.axhline(-DELTA_G2, color="#777", lw=0.7, ls=":")
    ax.set_ylabel("paired log-loss difference\n(negative = masking helps)"); ax.set_title("(b) Benefit of training-time masking (95% CI)"); ax.legend(frameon=False, loc="lower left", fontsize=6.5)
    ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks], rotation=45, ha="right", fontsize=6.5)
    for a in axs:
        for s_ in seps[:-1]: a.axvline(s_ + 0.4, color="#ccc", lw=0.6)
    cx = {}; x0 = 0
    for mech, lst, nm in order: cx[nm] = np.mean([xs[s] for s in lst])
    for nm, c in cx.items(): axs[0].text(c, 1.015, nm.replace("\n", " "), transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=7, fontweight="bold")
    fig.text(0.5, -0.02, "Grey band: $\\pm\\delta_{\\mathrm{retro}}$; dotted line: $-\\delta_{G2}$. Severity labels: $q$ = group-failure probability; % and days = stale-unit share and snapshot age; $b$ = bias; $k$ = noise scale in training SDs.", ha="center", fontsize=6.3, style="italic")
    save(fig, "fig5_ood_mechanisms")

# ---------------------------------------------------------------- Figure 6: calibration
def fig6():
    SCc = load_conf(); SCo = load_ood(); mp = pd.read_csv(os.path.join(OOD, "ood_model_summary.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.8), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]; sc = ["avail100", "deg25", "deg50", "deg75"]; x = [0, 25, 50, 75]
    for m in MOD5:
        y = [np.mean([SCc[(m, sd, s)]["ece30"] for sd in (2, 3, 4, 5)]) for s in sc]; ax.plot(x, y, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, lw=1.1, label=SHORT[m])
    ax.set_xlabel("within-feed units hidden (%)"); ax.set_ylabel("ECE (H = 30)"); ax.set_title("(a) Confirmation split"); ax.set_xticks(x)
    ax = axs[1]; sc = ["clean", "corr_q20", "corr_q40", "corr_q60"]; x = [0, 20, 40, 60]
    for m in MOD5:
        y = [float(mp[(mp.model == m) & (mp.scenario == s)].ece_H30.iloc[0]) for s in sc]; ax.plot(x, y, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, lw=1.1)
    ax.set_xlabel("probability of group failure $q$ (%)"); ax.set_title("(b) Correlated group failure"); ax.set_xticks(x)
    ax = axs[2]; heads = [("clean", "clean\ninput"), ("corr_q40", "corr.\nq40"), ("stale_p50_L28", "stale\n50%,28d"), ("bias_b30", "bias\nb.30"), ("noise_k50", "noise\nk.50")]
    for m in ["clean", "random_individual", "A_S_aug"]:
        y = [float(mp[(mp.model == m) & (mp.scenario == s)].cal_slope_H30.iloc[0]) for s, _ in heads]; ax.plot(range(len(heads)), y, color=COL[m], ls="none", marker=MK[m], ms=4.5)
    ax.axhline(1, color="#333", lw=0.7, ls=":"); ax.set_xticks(range(len(heads))); ax.set_xticklabels([l for _, l in heads], fontsize=6.3); ax.set_ylabel("calibration slope (H = 30)"); ax.set_title("(c) Slope at headline severities")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.text(0.5, -0.24, "ECE: 10-bin expected calibration error of raw probabilities at the 30-day horizon (lower is better). Slope: logistic recalibration slope (1 = calibrated; <1 over-confident); panel (c) shows the clean team, S-random team and A$_S$-aug.", ha="center", fontsize=6.3, style="italic")
    save(fig, "fig6_calibration")

if __name__ == "__main__":
    info = {}
    fig1(); info["fig2"] = fig2(); fig3(); fig4(); fig5(); fig6()
    json.dump(info, open(os.path.join(FIG, "figure_info.json"), "w"), indent=1); print("figures written to", FIG)
