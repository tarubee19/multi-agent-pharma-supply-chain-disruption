"""Phase 5 results: tables + figures from raw_{main,ood,ablations}.joblib (paired network bootstrap, B = 1000).

    python experiments/v2_p5_report.py
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/v2/phase5")
B = 1000
REF = "M0_reactive_default"


def frame(raw):
    rows, fails = [], []
    for r in raw:
        if not r["ok"]:
            fails.append(r); continue
        for x in r["rows"]:
            d = {k: v for k, v in x.items() if k not in ("m", "sigma", "info", "plan_scen_costs", "feas")}
            d["runtime"] = x["info"].get("runtime", x["info"].get("solve_time", 0.0)) or 0.0
            d["solver"] = str(x["info"].get("solver", ""))
            d["status"] = x["info"].get("status", None)
            d["feasible"] = all((v is True) or (not isinstance(v, bool) and float(v) <= 1e-6) for v in x["feas"].values())
            d["mean_m"] = float(np.mean(x["m"])) if x["m"] is not None else 1.0
            rows.append(d)
    return pd.DataFrame(rows), fails


def boot_diff(df, a, b, col, rng, B=B):
    """Paired cluster bootstrap over networks (both decision days of a network move together).
    Returns mean(a - b) per network-day, 95% CI, and the relative difference sum(a)/sum(b) - 1 with its CI."""
    pa = df[df.method == a].set_index(["split", "i", "t"])[col].rename("a")
    pb = df[df.method == b].set_index(["split", "i", "t"])[col].rename("b")
    m = pd.concat([pa, pb], axis=1, join="inner").reset_index()
    j = m
    m["net"] = m.split.astype(str) + "|" + m.i.astype(str)
    g = m.groupby("net")[["a", "b"]].sum()
    ga, gb = g.a.to_numpy(), g.b.to_numpy()
    pa, pb = m.a, m.b
    n = len(ga); nd = len(j)
    idx = rng.integers(0, n, size=(B, n))
    d = (ga - gb)
    bm = d[idx].sum(1) / nd
    rel = ga[idx].sum(1) / np.maximum(gb[idx].sum(1), 1e-9) - 1
    return dict(n_networks=n, n_cases=nd, mean_diff=d.sum() / nd, lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
                rel=ga.sum() / max(gb.sum(), 1e-9) - 1, rel_lo=np.percentile(rel, 2.5), rel_hi=np.percentile(rel, 97.5),
                p_a_better=float((bm < 0).mean()), wins=int((pa.to_numpy() < pb.to_numpy() - 1e-6).sum()),
                losses=int((pa.to_numpy() > pb.to_numpy() + 1e-6).sum()))


def summary(df, world="truth"):
    g = df.groupby("method", sort=False)
    s = pd.DataFrame({
        "mean_cost": g[f"{world}_total"].mean(), "median_cost": g[f"{world}_total"].median(),
        "p90_cost": g[f"{world}_total"].quantile(0.9),
        "shortage_cost": g[f"{world}_shortage"].mean(), "holding": g[f"{world}_holding"].mean(),
        "surge": g[f"{world}_surge"].mean(), "premium": g[f"{world}_premium"].mean(),
        "unmet_units": g[f"{world}_unmet_units"].mean(), "unmet_critical": g[f"{world}_unmet_critical"].mean(),
        "fill_rate": g[f"{world}_fill_rate"].mean(), "critical_fill": g[f"{world}_critical_fill_rate"].mean(),
        "crit_stockout_days": g[f"{world}_critical_stockout_days"].mean(),
        "runtime_s": g["runtime"].mean(), "runtime_max_s": g["runtime"].max(), "feasible": g["feasible"].mean(),
        "mean_m": g["mean_m"].mean(), "n": g.size()})
    ref = s.loc[REF, "mean_cost"] if REF in s.index else np.nan
    s.insert(1, "vs_M0_%", 100 * (s.mean_cost / ref - 1))
    return s


def compare(df, pairs, world, rng):
    out = []
    for a, b in pairs:
        for col in (f"{world}_total", f"{world}_unmet_units", f"{world}_unmet_critical"):
            if a in set(df.method) and b in set(df.method):
                r = boot_diff(df, a, b, col, rng); r.update(a=a, b=b, metric=col); out.append(r)
    return pd.DataFrame(out)


def fig_main(s, f, title, ci=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = s["vs_M0_%"].drop(index=[m for m in s.index if m == REF])
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(x) + 1.2))
    col = ["#2a6fbb" if v < 0 else "#b8b8b8" for v in x.to_numpy()]
    ax.barh(range(len(x)), x.to_numpy(), color=col, height=0.6)
    if ci is not None:                                            # 95% paired-bootstrap CI of the relative difference
        lo = np.array([100 * ci.get(m, (np.nan, np.nan))[0] for m in x.index]); hi = np.array([100 * ci.get(m, (np.nan, np.nan))[1] for m in x.index])
        ax.errorbar(x.to_numpy(), range(len(x)), xerr=[x.to_numpy() - lo, hi - x.to_numpy()], fmt="none", ecolor="#333", lw=0.8, capsize=2)
    lim = np.nanmax(np.abs(x.to_numpy())) * 1.6
    ax.set_xlim(-lim, max(lim * 0.35, 0.5))
    ax.set_yticks(range(len(x))); ax.set_yticklabels(x.index, fontsize=8); ax.invert_yaxis()
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_xlabel("mean window cost vs M0 reactive (%)  — lower is better")
    ax.set_title(title, fontsize=10)
    for k, v in enumerate(x.to_numpy()):
        ax.text(ax.get_xlim()[1], k, f"{v:+.1f}%", va="center", ha="right", fontsize=7, color="#333")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f, dpi=150); plt.close(fig)


def main():
    rng = np.random.default_rng(0)
    res = {}
    for tag in ("main", "ood", "ablations"):
        f = f"{OUT}/raw_{tag}.joblib"
        if not os.path.exists(f):
            print("missing", f); continue
        df, fails = frame(joblib.load(f))
        df.to_csv(f"{OUT}/{tag}_rows.csv", index=False)
        res[tag] = (df, fails)
        print(tag, len(df), "rows,", len(fails), "failed")
        for fl in fails[:3]:
            print("   ", fl["error"])
    lines = []
    if "main" in res:
        df = res["main"][0]
        for world in ("truth", "stress"):
            s = summary(df, world); s.to_csv(f"{OUT}/main_summary_{world}.csv")
            cm = compare(df, [(m, REF) for m in s.index if m != REF], world, rng)
            cm = cm[cm.metric == f"{world}_total"]
            ci = {r.a: (r.rel_lo, r.rel_hi) for r in cm.itertuples()}
            fig_main(s, f"{OUT}/fig_main_{world}.png", f"Phase 5: 100 test networks x 2 decision days ({world} world)\n"
                     "mean 26-week cost vs M0, 95% paired network-bootstrap CI", ci)
            lines.append(f"\n## main ({world})\n" + s.round(4).to_string())
        pairs = [("M6_SP_learned_risk", "M5_SP_historical_risk"), ("M6_SP_learned_risk", REF),
                 ("M5_SP_historical_risk", REF), ("M7_SP_learned_CVaR90", "M6_SP_learned_risk"),
                 ("M8_SP_learned_CVaR95", "M6_SP_learned_risk"), ("M6_SP_learned_risk", "M4_deterministic_EV"),
                 ("M4_deterministic_EV", REF), ("M3_greedy_proactive", REF), ("M1_reactive_fast_recourse", REF),
                 ("M2_paper_greedy_recourse", REF), ("ORACLE", REF), ("ORACLE", "M6_SP_learned_risk"),
                 ("S_historical_CVaR90", "M7_SP_learned_CVaR90")] + \
                [(m, "M6_SP_learned_risk") for m in sorted(set(df.method)) if m.startswith("S_learned")]
        for world in ("truth", "stress"):
            c = compare(df, pairs, world, rng); c.to_csv(f"{OUT}/main_paired_{world}.csv", index=False)
            lines.append(f"\n## paired bootstrap ({world})\n" + c.round(4).to_string())
        # where did disruptions happen: split by whether M0 had any shortage
        hit = df[df.method == REF].set_index(["i", "t"])["truth_unmet_units"] > 0
        df2 = df.join(hit.rename("disrupted"), on=["i", "t"])
        for flag in (True, False):
            s = summary(df2[df2.disrupted == flag], "truth")
            s.to_csv(f"{OUT}/main_summary_truth_disrupted_{flag}.csv")
            lines.append(f"\n## main truth, M0 had shortage = {flag} (n cases {int((hit == flag).sum())})\n" + s.round(4).to_string())
    if "ood" in res:
        df = res["ood"][0]
        for sp in sorted(set(df.split)):
            s = summary(df[df.split == sp], "truth"); s.to_csv(f"{OUT}/ood_{sp}_summary.csv")
            lines.append(f"\n## OOD {sp}\n" + s.round(4).to_string())
            c = compare(df[df.split == sp], [("M6_SP_learned_risk", "M5_SP_historical_risk"), ("M6_SP_learned_risk", REF),
                                             ("M7_SP_learned_CVaR90", REF), ("ORACLE", REF)], "truth", rng)
            c.to_csv(f"{OUT}/ood_{sp}_paired.csv", index=False)
            lines.append(c.round(4).to_string())
    if "ablations" in res:
        df = res["ablations"][0]
        s = summary(df, "truth")
        if "A_full" in s.index:
            s["vs_full_%"] = 100 * (s.mean_cost / s.loc["A_full", "mean_cost"] - 1)
        s.to_csv(f"{OUT}/ablations_summary.csv")
        lines.append("\n## ablations (truth)\n" + s.round(4).to_string())
    open(f"{OUT}/summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
