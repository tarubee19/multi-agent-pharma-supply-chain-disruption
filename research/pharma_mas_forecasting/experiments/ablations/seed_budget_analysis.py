"""Is going from 5 to 10 training seeds worthwhile? Uses the observed seed variability (test split, results/multiseed).
For each key paired contrast: seed SD (sigma_s), network-bootstrap half-width (w_net, seed-averaged), and the projected two-way half-width at n seeds:
 w_two(n) ~ sqrt(w_net^2 + (1.96*sigma_s)^2/n)   (variance components add: network sampling is independent of seed noise)
A conclusion 'changes' only if the CI's relation to 0 changes between n=5 and n=10; we also report the seed-component share of total variance
and the n needed for the seed component to fall below 25% of the network component (negligible). Cost per seed measured from logs."""
import os, numpy as np, pandas as pd
PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
d = pd.read_csv(os.path.join(PKG, "results", "multiseed", "paired_multiseed.csv"))
d["w_net"] = (d.net_hi - d.net_lo) / 2; d["w_two"] = (d.two_hi - d.two_lo) / 2
d["seed_part"] = np.sqrt(np.maximum(d.w_two ** 2 - d.w_net ** 2, 0))                   # measured seed contribution at n=S
S = d.n_seeds.iloc[0]
d["w_two_10"] = np.sqrt(d.w_net ** 2 + (1.96 * d.seed_sd) ** 2 / 10); d["w_two_5"] = np.sqrt(d.w_net ** 2 + (1.96 * d.seed_sd) ** 2 / S)
d["sig5"] = d["diff"].abs() > d.w_two_5; d["sig10"] = d["diff"].abs() > d.w_two_10
d["seed_share_var5"] = ((1.96 * d.seed_sd) ** 2 / S) / (d.w_two_5 ** 2)
d["n_seeds_for_seed_part_below_25pct"] = np.ceil(((1.96 * d.seed_sd) ** 2) / (0.25 * d.w_net ** 2)).clip(lower=1)
flip = d[d.sig5 != d.sig10]
d.to_csv(os.path.join(PKG, "results", "multiseed", "seed_budget.csv"), index=False)
print("contrasts", len(d), "| conclusion flips 5->10 seeds:", len(flip))
print("median seed share of total variance @5 seeds: %.3f  (90th pct %.3f)" % (d.seed_share_var5.median(), d.seed_share_var5.quantile(.9)))
print("median CI half-width shrink 5->10 seeds: %.1f%%" % (100 * (1 - (d.w_two_10 / d.w_two_5)).median()))
print("median seeds needed for seed noise <25%% of network noise: %d" % d.n_seeds_for_seed_part_below_25pct.median())
print(flip[["scenario", "H", "A", "B", "diff", "w_two_5", "w_two_10"]].round(5).to_string())
