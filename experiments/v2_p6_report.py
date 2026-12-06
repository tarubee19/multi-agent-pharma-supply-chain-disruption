"""Phase 6 results: tables (results/v2/phase6/) and figures (figures/v2/phase6/) from the raw_*.joblib files.

    python experiments/v2_p6_report.py
Paired network-cluster bootstrap (B = 1000; both decision days of a network resampled together).
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results/v2/phase6")
FIG = os.path.join(ROOT, "figures/v2/phase6")
B = 1000
REF0, REF1, STATIC, STATIC6, CL = "M0_reactive_default", "M1_reactive_fast_recourse", "M2_static_P5_SP", "M2s_static_t0_P6", "M4_CL_learned"
DROP = ("recs", "plan_info", "planned_vs_exec")


def frame(raw):
    rows, strata = [], []
    for r in raw:
        for x in r["rows"]:
            rows.append({k: v for k, v in x.items() if k not in DROP})
        if r.get("strata") and r["rows"]:
            x0 = r["rows"][0]
            strata.append(dict(split=x0["split"], i=x0["i"], t=x0["t"], **r["strata"]))
    df = pd.DataFrame(rows)
    st = pd.DataFrame(strata).drop_duplicates(["split", "i", "t"])
    if len(st):
        df = df.merge(st, on=["split", "i", "t"], how="left")
    base = df[df.method == REF1].set_index(["split", "i", "t", "var"])
    if len(base):
        prep = df.holding + df.surge + df.premium
        b = (base.holding + base.surge + base.premium)
        key = list(zip(df.split, df.i, df.t, df["var"]))
        df["prep_cost_excess"] = prep.to_numpy() - np.array([b.get(k, np.nan) for k in key])
        m0 = df[df.method == REF0].set_index(["split", "i", "t", "var"]).shortage
        df["m0_had_shortage"] = [m0.get(k, np.nan) > 0 for k in key]
        df["unnecessary_prep"] = np.where(~df.m0_had_shortage, np.maximum(df.prep_cost_excess, 0), 0.0)
    return df


def boot(df, a, b, col, rng):
    pa = df[df.method == a].set_index(["split", "i", "t"])[col].rename("a")
    pb = df[df.method == b].set_index(["split", "i", "t"])[col].rename("b")
    m = pd.concat([pa, pb], axis=1, join="inner").reset_index()
    if not len(m):
        return None
    m["net"] = m.split.astype(str) + "|" + m.i.astype(str)
    g = m.groupby("net")[["a", "b"]].sum()
    ga, gb = g.a.to_numpy(), g.b.to_numpy(); n, nd = len(ga), len(m)
    idx = rng.integers(0, n, size=(B, n))
    d = ga - gb
    bm = d[idx].sum(1) / nd
    rel = ga[idx].sum(1) / np.maximum(gb[idx].sum(1), 1e-9) - 1
    dd = (m.a - m.b).to_numpy()
    return dict(a=a, b=b, metric=col, n_networks=n, n_cases=nd, mean_diff=d.sum() / nd, lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
                median_case_diff=float(np.median(dd)), rel=ga.sum() / max(gb.sum(), 1e-9) - 1, rel_lo=np.percentile(rel, 2.5),
                rel_hi=np.percentile(rel, 97.5), p_a_better=float((bm < 0).mean()), wins=int((dd < -1e-6).sum()), losses=int((dd > 1e-6).sum()),
                ties=int((np.abs(dd) <= 1e-6).sum()))


def _cols(s, cols):
    return s[[c for c in cols if c in s.columns]]


def summary(df):
    g = df.groupby("method", sort=False)
    cols = dict(mean_cost=("total", "mean"), median_cost=("total", "median"), p90_cost=("total", lambda s: s.quantile(0.9)),
                premium=("premium", "mean"), surge=("surge", "mean"), holding=("holding", "mean"), shortage=("shortage", "mean"),
                prep_cost_excess=("prep_cost_excess", "mean"), unnecessary_prep=("unnecessary_prep", "mean"),
                late_prep_shortage=("late_prep_shortage", "mean"), unmet=("unmet_units", "mean"), crit_unmet=("unmet_critical", "mean"),
                fill=("fill_rate", "mean"), crit_fill=("critical_fill_rate", "mean"), backlog_days=("backlog_days", "mean"),
                restore_days=("restore_days_mean", "mean"), alt_shift=("alt_supplier_shift", "mean"), cap_util=("capacity_util", "mean"),
                n=("total", "size"))
    s = g.agg(**{k: v for k, v in cols.items() if v[0] in df.columns})
    for c in ("n_replans", "n_event_replans", "n_changed", "solver_fail", "kept_previous", "replan_time_mean", "replan_time_max",
              "obs_to_replan_days", "n_scen_mean", "wall"):
        if c in df.columns:
            s[c] = g[c].mean() if c != "replan_time_max" else g[c].max()
    if REF0 in s.index:
        s.insert(1, "vs_M0_%", 100 * (s.mean_cost / s.loc[REF0, "mean_cost"] - 1))
    if STATIC in s.index:
        s.insert(2, "vs_M2_%", 100 * (s.mean_cost / s.loc[STATIC, "mean_cost"] - 1))
    return s


def pairs_table(df, pairs, rng, cols=("total", "unmet_critical", "shortage", "unmet_units")):
    out = [boot(df, a, b, c, rng) for a, b in pairs for c in cols if a in set(df.method) and b in set(df.method)]
    return pd.DataFrame([x for x in out if x])


# --------------------------------------------------------------------------------------------- forecast + diagnosis
def forecast_eval(raw, name):
    P = [p for r in raw for p in r.get("extra", {}).get(f"forecast_{name}", [])]
    if not P:
        return {}, pd.DataFrame()
    d = pd.DataFrame(P, columns=["p", "y", "node", "t"])
    from sklearn.metrics import roc_auc_score
    out = dict(n=len(d), base_rate=float(d.y.mean()), mean_p=float(d.p.mean()), brier=float(((d.p - d.y) ** 2).mean()),
               brier_climatology=float(((d.y.mean() - d.y) ** 2).mean()),
               auc=float(roc_auc_score(d.y, d.p)) if d.y.nunique() > 1 else np.nan)
    d["bin"] = pd.qcut(d.p.rank(method="first"), 10, labels=False)
    cal = d.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    out["ece"] = float((cal.n * (cal.p - cal.y).abs()).sum() / cal.n.sum())
    return out, cal


def forecast_used(raw, name, labs):
    """Score the probabilities the method actually USED at each replan (F_30 after the Phase 4 transform: learned for
    M4, historical base rates for M3) against Phase 1 labels, eligible (not diagnosed-active, label-eligible) nodes."""
    from sklearn.metrics import roc_auc_score
    P = []
    for r in raw:
        for x in r["rows"]:
            if x["method"] != name or not x.get("recs"):
                continue
            lab = labs[x["split"]]; meta = lab["meta"]; sid = f"{x['split']}-{x['i']:05d}"
            gi = np.where(meta.scenario_id.to_numpy() == sid)[0]; gidx = {meta.node_id.iloc[g]: g for g in gi}
            for q in x["recs"]:
                for n, p in (q.get("risk_F30") or {}).items():
                    if n in q["active_nodes"] or n not in gidx:
                        continue
                    g = gidx[n]; y = lab["y"][30][g, q["t"]]
                    if lab["eligible"][g, q["t"]] and np.isfinite(y):
                        P.append((p, y))
    if not P:
        return {}
    a = np.array(P)
    return dict(n=len(a), base_rate=float(a[:, 1].mean()), mean_p=float(a[:, 0].mean()), brier=float(((a[:, 0] - a[:, 1]) ** 2).mean()),
                brier_climatology=float(((a[:, 1].mean() - a[:, 1]) ** 2).mean()),
                auc=float(roc_auc_score(a[:, 1], a[:, 0])) if len(set(a[:, 1])) > 1 and a[:, 0].std() > 0 else np.nan)


def stability(raw, name):
    """mean |p(t_k) - p(t_{k-1})| per node between consecutive replans (refreshed learned forecast)."""
    dif = []
    for r in raw:
        for x in r["rows"]:
            if x["method"] != name or not x.get("recs"):
                continue
            prev = None
            for q in x["recs"]:
                cur = q.get("risk_F30") or {}
                if prev is not None:
                    dif += [abs(cur[n] - prev[n]) for n in cur if n in prev and cur[n] > 0 and prev[n] > 0]
                prev = cur
    return float(np.mean(dif)) if dif else np.nan, len(dif)


def diagnosis_eval(raw, name):
    """Diagnosed-active nodes at each replan vs truth (evaluation only): recall / precision over (replan, node)."""
    from mapsc.prescribe.evaluation import truth_world
    tp = fp = fn = 0; cache = {}; delays = []
    for r in raw:
        for x in r["rows"]:
            if x["method"] != name or not x.get("recs"):
                continue
            key = (x["split"], x["i"])
            if key not in cache:
                cache[key] = truth_world(*key)
            sc = cache[key]
            reg = {m["node_id"]: m["region"] for m in sc["manufacturers"] + sc["api_suppliers"]}
            for q in x["recs"]:
                t = q["t"]
                true = set()
                for e in sc["events"]:
                    if e.get("category") == "supply" and "floor" in e and e["start"] <= t and (e.get("end") is None or e["end"] > t):
                        if e["node"].startswith("REGION-"):
                            true |= {n for n, g in reg.items() if f"REGION-{g}" == e["node"]}
                        elif e["node"] in reg:
                            true.add(e["node"])
                diag = set()
                for n in q["active_nodes"]:
                    diag |= {m for m, g in reg.items() if f"REGION-{g}" == n} if n.startswith("REGION-") else {n}
                tp += len(true & diag); fp += len(diag - true); fn += len(true - diag)
    return dict(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1), tp=tp, fp=fp, fn=fn)


def planned_vs_exec(raw, name):
    pv = [p for r in raw for x in r["rows"] if x["method"] == name for p in (x.get("planned_vs_exec") or [])]
    if not pv:
        return {}
    a = np.array(pv)
    return dict(n=len(a), planned_sum=float(a[:, 0].sum()), executed_sum=float(a[:, 1].sum()),
                corr=float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) if a[:, 0].std() > 0 and a[:, 1].std() > 0 else np.nan,
                mae=float(np.abs(a[:, 0] - a[:, 1]).mean()), share_exec_gt_plan=float((a[:, 1] > a[:, 0] + 1).mean()))


# --------------------------------------------------------------------------------------------- figures
def fig_bars(c, f, title, ref_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = c[c.metric == "total"].reset_index(drop=True)
    if not len(c):
        return
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(c) + 1.3))
    y = np.arange(len(c)); v = 100 * c.rel.to_numpy()
    ax.barh(y, v, color=["#2a6fbb" if x < 0 else "#c0c0c0" for x in v], height=0.55)
    ax.errorbar(v, y, xerr=[v - 100 * c.rel_lo, 100 * c.rel_hi - v], fmt="none", ecolor="#333", lw=0.8, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([f"{a}  vs  {b}" for a, b in zip(c.a, c.b)], fontsize=7.5); ax.invert_yaxis()
    ax.axvline(0, color="#444", lw=0.8)
    for k, (x, w, l_) in enumerate(zip(v, c.wins, c.losses)):
        ax.text(1.02, k, f"{x:+.1f}%  W{w}/L{l_}", transform=ax.get_yaxis_transform(), va="center", fontsize=7, color="#333")
    ax.set_xlabel(f"relative mean 26-week cost ({ref_label}); 95% paired network-bootstrap CI — lower is better", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_pve(raw, name, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pv = np.array([p for r in raw for x in r["rows"] if x["method"] == name for p in (x.get("planned_vs_exec") or [])])
    if not len(pv):
        return
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    lim = max(1.0, pv.max()) * 1.1
    ax.scatter(pv[:, 0] + 1, pv[:, 1] + 1, s=10, alpha=0.6, color="#2a6fbb", edgecolor="none")
    ax.plot([1, lim], [1, lim], color="#888", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("planned unmet units, next 4 weeks (+1)"); ax.set_ylabel("executed unmet units, next 4 weeks (+1)")
    ax.set_title("Planned vs physically executed (M4 replans)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f, dpi=150); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    rng = np.random.default_rng(0)
    lines, js = [], {}
    raws = {t: joblib.load(f"{OUT}/raw_{t}.joblib") for t in ("main", "ood", "ablations", "variants", "select") if os.path.exists(f"{OUT}/raw_{t}.joblib")}
    for t, raw in raws.items():
        fails = [r for r in raw if not r["ok"]]
        lines.append(f"{t}: {len(raw)} cases, {len(fails)} with failures " + "; ".join(e for r in fails for e in r.get("errors", []))[:400])
    if "select" in raws:
        df = frame(raws["select"]); s = summary(df); s.to_csv(f"{OUT}/validation_summary.csv")
        lines.append("\n## validation (threshold selection)\n" + s[[c for c in ["mean_cost", "vs_M0_%", "median_cost", "shortage", "holding", "surge"] if c in s.columns]].round(1).to_string())
    if "main" in raws:
        raw = raws["main"]; df = frame(raw); df.to_csv(f"{OUT}/main_rows.csv", index=False)
        s = summary(df); s.to_csv(f"{OUT}/main_summary.csv")
        lines.append("\n## main summary (test)\n" + s.round(3).to_string())
        pairs = [("M4_CL_learned", STATIC), ("M4_CL_learned", STATIC6), (STATIC6, STATIC), ("M5_CL_learned_conseq", "M4_CL_learned"),
                 ("M5_CL_learned_conseq", STATIC), ("M5_CL_learned_conseq", STATIC6), ("M4_CL_learned", "M3_CL_historical"),
                 ("M4_CL_learned", REF0), ("M4_CL_learned", REF1), ("M5_CL_learned_conseq", REF0), ("M3_CL_historical", STATIC),
                 (STATIC, REF0), (STATIC6, REF0), (REF1, REF0), ("M6_CL_oracle", "M4_CL_learned"), ("M6_CL_oracle", REF0),
                 ("M2p_P5_label_status", STATIC)]
        c = pairs_table(df, pairs, rng); c.to_csv(f"{OUT}/main_paired.csv", index=False)
        lines.append("\n## main paired bootstrap\n" + c.round(4).to_string())
        fig_bars(c[c.a.isin(["M4_CL_learned", "M5_CL_learned_conseq", "M3_CL_historical", STATIC6, STATIC, "M6_CL_oracle", REF1])
                   & c.b.isin([STATIC, REF0, STATIC6, "M4_CL_learned"])],
                 f"{FIG}/fig_main_paired.png", "Phase 6 main (test): closed loop vs static plans and reactive", "a vs b")
        for col, lab in (("m0_had_shortage", "disrupted (M0 had shortage)"), ("multi_correlated", "multiple correlated onsets"),
                         ("demand_surge_with_supply", "demand surge with supply disruption")):
            if col in df.columns:
                for flag in (True, False):
                    d2 = df[df[col] == flag]
                    if d2.empty:
                        continue
                    s2 = summary(d2); s2.to_csv(f"{OUT}/main_stratum_{col}_{flag}.csv")
                    c2 = pairs_table(d2, [("M4_CL_learned", STATIC), ("M4_CL_learned", STATIC6), ("M5_CL_learned_conseq", "M4_CL_learned"),
                                          ("M4_CL_learned", REF0)], rng, cols=("total",))
                    c2.to_csv(f"{OUT}/main_stratum_{col}_{flag}_paired.csv", index=False)
                    lines.append(f"\n## stratum {lab} = {flag}: {d2[['split','i','t']].drop_duplicates().shape[0]} cases\n"
                                 + _cols(s2, ["mean_cost", "vs_M0_%", "vs_M2_%", "median_cost", "shortage", "prep_cost_excess"]).round(2).to_string()
                                 + "\n" + c2[["a", "b", "rel", "rel_lo", "rel_hi", "wins", "losses"]].round(4).to_string())
        from mapsc.forecast.labels import build_node_labels
        labs = {"test": build_node_labels(os.path.join(ROOT, "data_v2"), "test")}
        js["forecast_used_by_planner"] = {nm: forecast_used(raw, nm, labs) for nm in ("M4_CL_learned", "M3_CL_historical")}
        fe = {}
        for nm in ("M4_CL_learned",):
            o, cal = forecast_eval(raw, nm)
            o["update_stability_mean_abs_dF30"], o["n_stability_pairs"] = stability(raw, nm)
            fe[nm] = o
            if len(cal):
                cal.to_csv(f"{OUT}/forecast_calibration_{nm}.csv")
        js["forecast_after_updates"] = fe
        js["diagnosis_vs_truth_M4"] = diagnosis_eval(raw, "M4_CL_learned")
        js["diagnosis_vs_truth_A_heuristic"] = None
        js["planned_vs_executed_M4"] = planned_vs_exec(raw, "M4_CL_learned")
        js["planned_vs_executed_M2s"] = planned_vs_exec(raw, STATIC6)
        js["pre_t_identical_all"] = bool(df.pre_t_identical.all())
        sv = [q["scen"] for r in raw for x in r["rows"] for q in (x.get("recs") or []) if q.get("scen")]
        js["scenario_validity"] = dict(n=len(sv), max_abs_weight_sum_err=float(max(abs(q["weight_sum"] - 1) for q in sv)) if sv else None,
                                       min_weight=float(min(q["weight_min"] for q in sv)) if sv else None)
        fig_pve(raw, "M4_CL_learned", f"{FIG}/fig_planned_vs_executed.png")
        lines.append("\n## forecast / diagnosis / planned-vs-executed\n" + json.dumps(js, indent=1, default=float))
    if "ood" in raws:
        df = frame(raws["ood"]); df.to_csv(f"{OUT}/ood_rows.csv", index=False)
        for sp in sorted(set(df.split)):
            d2 = df[df.split == sp]; s = summary(d2); s.to_csv(f"{OUT}/ood_{sp}_summary.csv")
            c = pairs_table(d2, [("M4_CL_learned", STATIC), ("M4_CL_learned", STATIC6), ("M5_CL_learned_conseq", "M4_CL_learned"),
                                 ("M4_CL_learned", "M3_CL_historical"), ("M4_CL_learned", REF0), ("M6_CL_oracle", REF0)], rng, cols=("total", "unmet_critical"))
            c.to_csv(f"{OUT}/ood_{sp}_paired.csv", index=False)
            lines.append(f"\n## OOD {sp}\n" + _cols(s, ["mean_cost", "vs_M0_%", "vs_M2_%", "median_cost", "shortage", "crit_fill"]).round(3).to_string()
                         + "\n" + c[["a", "b", "metric", "rel", "rel_lo", "rel_hi", "wins", "losses"]].round(4).to_string())
    if "ablations" in raws:
        df = frame(raws["ablations"]); df.to_csv(f"{OUT}/ablations_rows.csv", index=False)
        s = summary(df); s["vs_M4_%"] = 100 * (s.mean_cost / s.loc[CL, "mean_cost"] - 1); s.to_csv(f"{OUT}/ablations_summary.csv")
        c = pairs_table(df, [(m, CL) for m in s.index if m != CL], rng, cols=("total",)); c.to_csv(f"{OUT}/ablations_paired.csv", index=False)
        fig_bars(c, f"{FIG}/fig_ablations.png", "Phase 6 ablations (test 0-5 x 2 days), each vs M4 closed loop", "a vs M4")
        lines.append("\n## ablations\n" + _cols(s, ["mean_cost", "vs_M4_%", "vs_M0_%", "median_cost", "shortage", "prep_cost_excess", "n_replans", "replan_time_mean"]).round(3).to_string()
                     + "\n" + c[["a", "b", "rel", "rel_lo", "rel_hi", "wins", "losses"]].round(4).to_string())
    if "variants" in raws:
        df = frame(raws["variants"]); df.to_csv(f"{OUT}/variants_rows.csv", index=False)
        for v in sorted(set(df["var"])):
            d2 = df[df["var"] == v]; s = summary(d2); s.to_csv(f"{OUT}/variant_{v}_summary.csv")
            c = pairs_table(d2, [("M4_CL_learned", STATIC), ("M4_CL_learned", STATIC6), ("M5_CL_learned_conseq", "M4_CL_learned"),
                                 ("M4_CL_learned", REF0)], rng, cols=("total",))
            c.to_csv(f"{OUT}/variant_{v}_paired.csv", index=False)
            lines.append(f"\n## variant {v}\n" + _cols(s, ["mean_cost", "vs_M0_%", "vs_M2_%", "median_cost", "shortage"]).round(3).to_string()
                         + "\n" + c[["a", "b", "rel", "rel_lo", "rel_hi", "wins", "losses"]].round(4).to_string())
    json.dump(js, open(f"{OUT}/diagnostics.json", "w"), indent=1, default=float)
    open(f"{OUT}/summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
