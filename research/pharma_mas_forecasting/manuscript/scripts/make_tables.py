"""Generate LaTeX tables 3-5 (+appendix) and results_numbers.json from stored artifacts.   python manuscript/scripts/make_tables.py"""
import os, json
from common import *

TAB = os.path.join(MS, "tables"); os.makedirs(TAB, exist_ok=True)
MODELS = ["clean", "fixed_individual", "random_individual", "fixed_common_f50", "random_common_R2", "armM", "A_aug", "E_aug", "A_S_aug", "E_S_aug"]
ROWN = {"clean": "Clean-trained team", "fixed_individual": "S-fixed team (individual levels)", "random_individual": "S-random team (individual levels)", "fixed_common_f50": "S-fixed team (common level)",
        "random_common_R2": "S-random team (common level)", "armM": "Coordinator-level masking (Arm M)", "A_aug": "Centralised A-aug (feed-level)", "E_aug": "Single agent E-aug (feed-level)",
        "A_S_aug": "Centralised A$_S$-aug (matched)", "E_S_aug": "Single agent E$_S$-aug (matched)"}
OOD5 = ["clean", "fixed_individual", "random_individual", "A_S_aug", "E_S_aug"]
NUM = {}


def f5(x): return f"{x:.5f}"
def f4(x): return f"{x:.4f}"
def sgn(x, d=5): return f"{x:+.{d}f}".replace("-", "$-$")


def bold_min(vals, fmt):
    m = min(vals); return [("\\textbf{%s}" % fmt(v)) if v == m else fmt(v) for v in vals]


# ------------------------------------------------------------------ Table 3: confirmation
def table_confirm():
    SC = load_conf(); bt = Boot(SC, CONF_SCEN, MODELS); seeds = bt.seeds
    cols = [("ALL", "All 10"), ("feed_outage", "Feed outage"), ("within_feed_degradation", "Within-feed"), ("compound", "Compound")]
    mean = {g: {m: float(bt.point(m, CONF_GROUPS[g]).mean()) for m in MODELS} for g, _ in cols}
    sd = {g: {m: float(bt.point(m, CONF_GROUPS[g]).std(ddof=1)) for m in MODELS} for g, _ in cols}
    auc = {m: float(np.mean([SC[(m, sd_, s)]["auroc30"] for sd_ in seeds for s in CONF_SCEN])) for m in MODELS}
    auc_deg = {m: float(np.mean([SC[(m, sd_, s)]["auroc30"] for sd_ in seeds for s in CONF_GROUPS["within_feed_degradation"]])) for m in MODELS}
    ece_deg = {m: float(np.mean([SC[(m, sd_, s)]["ece30"] for sd_ in seeds for s in CONF_GROUPS["within_feed_degradation"]])) for m in MODELS}
    NUM["confirm_mean"] = mean; NUM["confirm_sd"] = sd; NUM["confirm_auroc30_all"] = auc; NUM["confirm_auroc30_deg"] = auc_deg; NUM["confirm_ece30_deg"] = ece_deg
    NUM["confirm_n_networks"] = bt.nn; NUM["confirm_seeds"] = seeds
    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "Model & All 10 & Feed outage & Within-feed & Compound & AUROC & ECE \\\\", " & & (4) & degradation (3) & (3, held out) & (within-feed) & (within-feed) \\\\", "\\midrule"]
    colv = {g: bold_min([mean[g][m] for m in MODELS], f5) for g, _ in cols}
    mx = max(auc_deg.values()); mn = min(ece_deg.values())
    for i, m in enumerate(MODELS):
        if m in ("A_aug", "A_S_aug"): L.append("\\addlinespace")
        au = f"{auc_deg[m]:.4f}"; ec = f"{ece_deg[m]:.4f}"
        au = "\\textbf{%s}" % au if auc_deg[m] == mx else au; ec = "\\textbf{%s}" % ec if ece_deg[m] == mn else ec
        L.append(ROWN[m] + " & " + " & ".join(colv[g][i] for g, _ in cols) + f" & {au} & {ec} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_confirm.tex"), "w").write("\n".join(L) + "\n")


# ------------------------------------------------------------------ Table 4: OOD
def table_ood():
    from research.pharma_mas_forecasting.PLAN_B.ood_experiment import ood_transforms as T
    mp = pd.read_csv(os.path.join(OOD, "ood_model_summary.csv")); lab = {"clean": "Clean input", "corr_q20": "Correlated failure, $q=0.2$", "corr_q40": "Correlated failure, $q=0.4$ (headline)", "corr_q60": "Correlated failure, $q=0.6$",
           "stale_p25_L28": "Stale, 25\\% of units, 28 d", "stale_p50_L28": "Stale, 50\\%, 28 d (headline)", "stale_p75_L28": "Stale, 75\\%, 28 d", "stale_p50_L14": "Stale, 50\\%, 14 d", "stale_p50_L56": "Stale, 50\\%, 56 d",
           "bias_b15": "Bias, $b=0.15$", "bias_b30": "Bias, $b=0.30$ (headline)", "bias_b50": "Bias, $b=0.50$", "noise_k25": "Noise, $k=0.25$", "noise_k50": "Noise, $k=0.5$ (headline)", "noise_k100": "Noise, $k=1.0$"}
    order = ["clean", "corr_q20", "corr_q40", "corr_q60", "stale_p25_L28", "stale_p50_L14", "stale_p50_L28", "stale_p50_L56", "stale_p75_L28", "bias_b15", "bias_b30", "bias_b50", "noise_k25", "noise_k50", "noise_k100"]
    L = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", "Scenario & Clean team & S-fixed team & S-random team & A$_S$-aug & E$_S$-aug \\\\", "\\midrule"]
    val = {}
    for s in order:
        v = [float(mp[(mp.model == m) & (mp.scenario == s)].logloss.iloc[0]) for m in OOD5]; val[s] = dict(zip(OOD5, v))
        b = bold_min(v, f5); L.append(lab[s] + " & " + " & ".join(b) + " \\\\")
        if s in ("clean", "corr_q60", "stale_p75_L28", "bias_b50"): L.append("\\midrule")
    L[-1] = L[-1] if L[-1] != "\\midrule" else L[-1]
    L += ["\\bottomrule", "\\end{tabular}"]
    L = [l for i, l in enumerate(L) if not (l == "\\midrule" and L[i - 1] == "\\midrule")]
    open(os.path.join(TAB, "tab_ood.tex"), "w").write("\n".join(L) + "\n"); NUM["ood_logloss"] = val
    NUM["ood_auroc30"] = {s: {m: float(mp[(mp.model == m) & (mp.scenario == s)].auroc_H30.iloc[0]) for m in OOD5} for s in order}
    NUM["ood_ece30"] = {s: {m: float(mp[(mp.model == m) & (mp.scenario == s)].ece_H30.iloc[0]) for m in OOD5} for s in order}
    NUM["ood_slope30"] = {s: {m: float(mp[(mp.model == m) & (mp.scenario == s)].cal_slope_H30.iloc[0]) for m in OOD5} for s in order}
    NUM["ood_brier"] = {s: {m: float(mp[(mp.model == m) & (mp.scenario == s)].brier.iloc[0]) for m in OOD5} for s in order}


# ------------------------------------------------------------------ Table 5: statistics
CLS = {"superior": "superior", "equivalent": "equivalent", "inferior": "inferior", "inconclusive": "inconclusive"}


def conf_stats():
    SC = load_conf(); bt = Boot(SC, CONF_SCEN, MODELS); out = {}
    for tag, dl in (("retro", DELTA_RETRO), ("g2", DELTA_G2)):
        TEAMS = ["fixed_individual", "random_individual"]; MATCHED = ["A_S_aug", "E_S_aug"]
        prim = classify([bt.diff(t, m, CONF_GROUPS["ALL"], dl) | dict(group="ALL") for t in TEAMS for m in MATCHED])
        sec = classify([bt.diff(t, m, CONF_GROUPS[g], dl) | dict(group=g) for g in ("feed_outage", "within_feed_degradation", "compound") for t in TEAMS for m in MATCHED])
        pairs = [(t, b) for t in TEAMS for b in ("clean", "fixed_common_f50" if t.startswith("fixed") else "random_common_R2", "A_aug", "E_aug", "armM")] + [("random_individual", "fixed_individual"), ("A_S_aug", "A_aug"), ("E_S_aug", "E_aug")]
        desc = classify([bt.diff(a, b, CONF_GROUPS[g], dl) | dict(group=g) for g in CONF_GROUPS for a, b in pairs])
        out[tag] = dict(prim=prim, sec=sec, desc=desc)
    # replication check against the stored analysis (retro margin)
    st = pd.read_csv(os.path.join(CONF, "confirmation_contrasts.csv")); chk = []
    for fam, key in (("PRIMARY", "prim"), ("SECONDARY", "sec"), ("DESCRIPTIVE", "desc")):
        sd_ = st[st.family.str.startswith(fam)].reset_index(drop=True); mine = out["retro"][key].reset_index(drop=True)
        mine_g = mine["group"].replace({"compound": "compound(held out)"})
        chk.append(float(np.max(np.abs(sd_["diff"].to_numpy() - mine["diff"].to_numpy()))))
        assert (sd_.a == mine.a).all() and (sd_.b == mine.b).all() and (sd_.group == mine_g).all()
        cls = sd_["class"].str.split().str[0].str.lower(); assert (cls.to_numpy() == mine["class"].to_numpy()).all(), (fam, cls.to_numpy(), mine["class"].to_numpy())
    NUM["confirm_replication_maxabs_diff"] = chk
    return out, bt


def row(cells): return " & ".join(cells) + " \\\\"


def table_stats(cs):
    P, G = cs["retro"], cs["g2"]
    def find(df, a, b, g): r = df[(df.a == a) & (df.b == b) & (df["group"] == g)].iloc[0]; return r
    def line(label, a, b, g, key):
        r = find(P[key], a, b, g); r2 = find(G[key], a, b, g)
        sd = ";\\,".join(f"{x*1000:+.2f}".replace("-", "$-$") for x in r["seed_diffs"])
        return row([label, sgn(r["diff"]), f"[{sgn(r['lo'])}, {sgn(r['hi'])}]", f"{r['n_same']}/4", CLS[r["class"]], CLS[r2["class"]]])
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", "Contrast (first $-$ second) & Difference & 95\\% CI & Seeds & \\multicolumn{2}{c}{Classification at $\\delta$} \\\\", " & & & same sign & $0.00173$ & $0.0057$ \\\\", "\\midrule",
         "\\multicolumn{6}{@{}l}{\\textit{Masking effect (within-feed degradation, 3 scenarios)}} \\\\",
         line("S-fixed team $-$ clean team", "fixed_individual", "clean", "within_feed_degradation", "desc"), line("S-random team $-$ clean team", "random_individual", "clean", "within_feed_degradation", "desc"),
         "\\multicolumn{6}{@{}l}{\\textit{Primary family: team $-$ matched centralised model (all 10 scenarios)}} \\\\",
         line("S-fixed team $-$ A$_S$-aug", "fixed_individual", "A_S_aug", "ALL", "prim"), line("S-fixed team $-$ E$_S$-aug", "fixed_individual", "E_S_aug", "ALL", "prim"),
         line("S-random team $-$ A$_S$-aug", "random_individual", "A_S_aug", "ALL", "prim"), line("S-random team $-$ E$_S$-aug", "random_individual", "E_S_aug", "ALL", "prim"),
         "\\multicolumn{6}{@{}l}{\\textit{Within-feed degradation only (secondary family)}} \\\\",
         line("S-fixed team $-$ A$_S$-aug", "fixed_individual", "A_S_aug", "within_feed_degradation", "sec"), line("S-random team $-$ A$_S$-aug", "random_individual", "A_S_aug", "within_feed_degradation", "sec"),
         "\\multicolumn{6}{@{}l}{\\textit{Masking design (all 10 scenarios)}} \\\\",
         line("S-random $-$ S-fixed team", "random_individual", "fixed_individual", "ALL", "desc"), line("S-random individual $-$ common level", "random_individual", "random_common_R2", "ALL", "desc"),
         line("S-fixed individual $-$ common level", "fixed_individual", "fixed_common_f50", "ALL", "desc"),
         line("A$_S$-aug $-$ A-aug (unit masking, centralised)", "A_S_aug", "A_aug", "ALL", "desc"), "\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_stats_confirm.tex"), "w").write("\n".join(L) + "\n")
    # numbers dump
    def rec(df, a, b, g): r = find(df, a, b, g); return dict(diff=float(r["diff"]), lo=float(r["lo"]), hi=float(r["hi"]), seeds=[float(x) for x in r["seed_diffs"]], n_same=int(r["n_same"]), cls=r["class"])
    NUM["confirm_contrasts"] = {tag: {f"{a}|{b}|{g}": rec(cs[tag][k], a, b, g) for k, a, b, g in [
        ("desc", "fixed_individual", "clean", "within_feed_degradation"), ("desc", "random_individual", "clean", "within_feed_degradation"), ("desc", "fixed_individual", "clean", "ALL"), ("desc", "random_individual", "clean", "ALL"),
        ("prim", "fixed_individual", "A_S_aug", "ALL"), ("prim", "fixed_individual", "E_S_aug", "ALL"), ("prim", "random_individual", "A_S_aug", "ALL"), ("prim", "random_individual", "E_S_aug", "ALL"),
        ("sec", "fixed_individual", "A_S_aug", "within_feed_degradation"), ("sec", "fixed_individual", "E_S_aug", "within_feed_degradation"), ("sec", "random_individual", "A_S_aug", "within_feed_degradation"), ("sec", "random_individual", "E_S_aug", "within_feed_degradation"),
        ("desc", "random_individual", "fixed_individual", "ALL"), ("desc", "random_individual", "fixed_individual", "within_feed_degradation"), ("desc", "random_individual", "random_common_R2", "ALL"), ("desc", "fixed_individual", "fixed_common_f50", "ALL"),
        ("desc", "A_S_aug", "A_aug", "ALL"), ("desc", "E_S_aug", "E_aug", "ALL"), ("desc", "A_S_aug", "A_aug", "within_feed_degradation"), ("desc", "random_individual", "armM", "feed_outage"), ("desc", "fixed_individual", "armM", "feed_outage"),
        ("desc", "random_individual", "clean", "feed_outage"), ("desc", "random_individual", "clean", "compound"), ("desc", "fixed_individual", "clean", "feed_outage"), ("desc", "fixed_individual", "clean", "compound")]} for tag in ("retro", "g2")}


def ood_tables():
    R = pd.read_csv(os.path.join(OOD, "ood_contrasts_retro_delta_0.00173.csv")); Gd = pd.read_csv(os.path.join(OOD, "ood_contrasts_g2_delta_0.0057.csv"))
    R = R[R.metric == "ll"]; Gd = Gd[Gd.metric == "ll"]; key = ["family", "a", "b", "scenario"]
    M = R.merge(Gd[key + ["class"]], on=key, suffixes=("", "_g2")); NUM["ood_contrasts"] = {}
    names = {"random_individual": "S-random team", "clean": "clean team", "A_S_aug": "A$_S$-aug", "E_S_aug": "E$_S$-aug", "A_aug": "A-aug", "E_aug": "E-aug", "fixed_individual": "S-fixed team"}
    mech = {"corr": "Correlated failure", "stale": "Stale information", "bias": "Systematic bias", "noise": "Reading noise"}
    def short(c): return {"SUPERIOR": "superior", "equivalent": "equivalent", "INFERIOR": "inferior", "inconclusive": "inconclusive"}[c.split()[0]]
    prim = M[M.family.str.startswith("PRIMARY")]
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", "Mechanism (headline severity) & Contrast (first $-$ second) & Difference & 95\\% CI & \\multicolumn{2}{c}{Class at $\\delta$ = 0.00173 / 0.0057} \\\\", "\\midrule"]
    lastm = None
    for _, r in prim.iterrows():
        mm = mech[r.mechanism]; lab = f"{names[r.a]} $-$ {names[r.b]}"
        L.append(row([mm if mm != lastm else "", lab, sgn(r["diff"]), f"[{sgn(r['lo'])}, {sgn(r['hi'])}]", short(r["class"]), short(r["class_g2"])])); lastm = mm
        NUM["ood_contrasts"][f"{r.a}|{r.b}|{r.scenario}"] = dict(diff=float(r["diff"]), lo=float(r["lo"]), hi=float(r["hi"]), seeds=str(r["seed_diffs"]), n_same=int(r["n_seeds_same_sign"]), cls=r["class"], cls_g2=r["class_g2"])
        if r.b == "E_aug": L.append("\\midrule")
    if L[-1] == "\\midrule": L = L[:-1]
    L += ["\\bottomrule", "\\end{tabular}"]; open(os.path.join(TAB, "tab_stats_ood.tex"), "w").write("\n".join(L) + "\n")
    sec = M[~M.family.str.startswith("PRIMARY")]
    for _, r in sec.iterrows(): NUM["ood_contrasts"][f"{r.a}|{r.b}|{r.scenario}|{r.family.split()[0]}"] = dict(diff=float(r["diff"]), lo=float(r["lo"]), hi=float(r["hi"]), n_same=int(r["n_seeds_same_sign"]), cls=r["class"], cls_g2=r["class_g2"])
    fl = pd.read_csv(os.path.join(OOD, "ood_flags.csv")); NUM["ood_flags"] = fl.to_dict("records")


if __name__ == "__main__":
    table_confirm(); table_ood(); cs, bt = conf_stats(); table_stats(cs); ood_tables()
    NUM["delta_retro"] = DELTA_RETRO; NUM["delta_g2"] = DELTA_G2
    json.dump(NUM, open(os.path.join(MS, "tables", "results_numbers.json"), "w"), indent=1, default=float); print("tables written; replication max |diff| =", NUM["confirm_replication_maxabs_diff"])
