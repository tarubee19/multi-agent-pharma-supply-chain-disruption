"""Aggregate architecture-property analyses (P1-P4b) over the 5 training seeds (test split). Seeds are the replication unit for the property metrics
(each seed's own CI is a network bootstrap); we report mean over seeds, seed SD and the number of seeds whose paired difference is negative."""
import os, numpy as np, pandas as pd
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); D = os.path.join(PKG, "results", "ablations")
suf = lambda s: "" if s == 0 else f"_seed{s}"; seeds = range(5); L = []
def load(n): return [pd.read_csv(os.path.join(D, f"{n}{suf(s)}.csv")).assign(seed=s) for s in seeds]
p1 = pd.concat(load("mas_p1_provenance")); p2 = pd.concat(load("mas_p2_deletion_faithfulness")); p3 = pd.concat(load("mas_p3_corroboration")); p4 = pd.concat(load("mas_p4b_silent_corruption"))
a = p1[~p1.rowset.str.startswith("type")].groupby(["definition", "rowset", "arch"]).agg(n=("n", "mean"), mean=("top1_agrees", "mean"), seed_sd=("top1_agrees", "std"), seeds_pos=("top1_agrees", lambda x: int((x > 0).sum()))).reset_index()
a.to_csv(os.path.join(PKG, "results", "final", "p1_provenance_5seeds.csv"), index=False)
b = p2.groupby(["rowset", "arch"]).agg(n=("n", "mean"), drop_top=("drop_top", "mean"), drop_random=("drop_random_other", "mean"), diff=("diff", "mean"), diff_sd=("diff", "std"), frac=("frac_top_gt_random", "mean")).reset_index()
b.to_csv(os.path.join(PKG, "results", "final", "p2_faithfulness_5seeds.csv"), index=False)
c = p3.groupby("alerts_supported_by").agg(share=("share_of_alerts", "mean"), precision=("precision", "mean"), precision_sd=("precision", "std")).reset_index()
c.to_csv(os.path.join(PKG, "results", "final", "p3_corroboration_5seeds.csv"), index=False)
base = p4[p4.corrupted == "none"].set_index("seed"); rows = []
for f in ("weather", "logistics", "operations", "regulatory", "financial", "network"):
    x = p4[p4.corrupted == f].set_index("seed"); dmg = x[["A", "A_aug", "D", "E_single_agent", "E_aug"]] - base[["A", "A_aug", "D", "E_single_agent", "E_aug"]]
    r = dict(feed=f, **{f"dmg_{k}": dmg[k].mean() for k in dmg}, **{f"sd_{k}": dmg[k].std() for k in dmg})
    for ref in ("A_aug", "E_aug"):
        d = dmg["D"] - dmg[ref]; r[f"D_minus_{ref}"] = d.mean(); r[f"D_minus_{ref}_sd"] = d.std(); r[f"D_minus_{ref}_seeds_neg"] = int((d < 0).sum())
    rows.append(r)
q = pd.DataFrame(rows); q.to_csv(os.path.join(PKG, "results", "final", "p4b_corruption_5seeds.csv"), index=False)
pd.set_option("display.width", 220); print(a.round(3).to_string()); print(b.round(3).to_string()); print(c.round(3).to_string()); print(q.round(5).to_string())
