# Statistical audit of superiority and equivalence claims (Phase 6, Task 2)

Numbers: `results/final/equivalence_audit.csv` (every primary cell, nominal and Holm-adjusted p, 95% CI, margin, smallest margin that would support equivalence) and `equivalence_audit_summary.csv`. Script: `experiments/ablations/equivalence_audit.py` (reads stored contrast tables only; no model re-evaluation, no holdout).

## 1. Chronology (commit order in git is the record; the container clock is not reliable)
| Step | What happened | Commit | Data touched |
|---|---|---|---|
| 1 | Benchmark, specialists, D, A..F built; design choices (follow-up budget b*, Platt-vs-raw calibration, alert thresholds) selected on G1 **validation**. | c00cb95..1127079 | G1 val; G1 test used for reporting |
| 2 | Frozen design evaluated once on `holdout_iid`. Never reused. | fffd59a | G1 holdout (once) |
| 3 | 5-seed GBM runs on G1 **test** (seeds 0-4, A, A_aug, D, E, E_aug, C1, F) and failure-trained single agent E_aug. All D-vs-A_aug/E_aug test contrasts became visible here. | fd80012, f15aff6..0471bb9, ca862ed | G1 test (seen) |
| 4 | Primary family (D-A_aug, D-E_aug x 4 availabilities x 4 horizons = 32), Holm, and an equivalence margin of 0.5% of A_aug log loss (D22) were declared **at the final analysis, after the step-3 results were visible**. Result: 0/32 significant, 31/32 equivalent, 1 inconclusive (100%, H7). | 1b65d61, 8fd092f | G1 test (seen) |
| 5 | The margin was replaced by the exchange-rate rule (D26): delta_H = log-loss change equal to 1 pp of sensitivity at a 5% alert rate, derived from A vs A_aug at q = .25/.5/.75 on G1 **validation only** (`margin_derivation.py`). Written after step 4. `margin.json` was committed before any G2, GRU or corruption-replication result existed. | 4e3d0b2, 6d08434 | G1 val; no test data enters the number |
| 6 | Corruption replication, G2 frozen transfer and GRU(1 seed) run under the frozen margin. | 086ce44..76c49d8, c661d79 | G1 test (reused), G2 test |
| 7 | G2 retrain (3 seeds) analysed with the frozen G1 margin, Holm over 32. Seed 0 was inspected before seeds 1-2 finished; the 3-seed plan was fixed in advance and not altered. G2 type metadata and per-type analysis were added after seeing G2 results (exploratory). | efb59ae..55d8636 | G2 test (seen) |
| 8 | Phase 6: pre-registration (`PREREGISTRATION_G2_CONFIRM.md`) committed BEFORE scoring a fresh G2 split (`confirm`, 400 new networks, seed 20260404); frozen G2 models evaluated once. | see git log (pre-registration commit precedes `results/g2_confirm`) | G2 confirm (fresh) |

### Direction of the retrospective step
Replacing the 0.5%-of-log-loss margin by the exchange-rate margin made the margin larger (H30: .00179 vs about .00062; H7: .00064 vs about .00018; H60: .00316 vs about .00106; roughly 3x), and it converted the single inconclusive cell into "equivalent". That change was motivated by wanting an operationally anchored rather than arbitrary margin, and the number uses validation data only, but the substitution happened after the result was known, in the direction that favours the null. It is therefore **not** a clean pre-specification for G1. The audit reports the margin-free quantity delta_min (the smallest symmetric margin whose TOST would still have rejected) so a reader can apply their own margin: in G1, delta_min is at most 0.30 x the frozen margin in every one of the 32 cells (median 0.17), i.e. G1 equivalence would also hold at a margin about 3.3 x tighter than the frozen one, which is about equal to the old 0.5% margin (31/32 equivalent, 1 cell inconclusive at delta_min/delta = 0.30, because 0.5% at H7 is 0.35 x delta).

## 2. What may be called confirmatory
| Claim | Status | Reason |
|---|---|---|
| G1: D has no detectable advantage over A_aug/E_aug (0/32 Holm-significant) | **Retrospective / exploratory** (hypothesis family fixed after seeing test contrasts) | Test split reused across phases; still informative as a null because no cell is anywhere near significance after Holm (min adjusted p 0.78), and nominal p<.05 cells (1 vs A_aug, 3 vs E_aug) are all in the direction D better and vanish after Holm. |
| G1: D equivalent to A_aug/E_aug within the frozen margin (32/32) | **Retrospective** | Margin substituted after results; use delta_min. |
| G2 retrain: frozen margin, frozen family, new generator, models trained on G2 train, evaluated on G2 test | **Confirmatory with respect to the margin and family** (both fixed before any G2 retrain result), but the G2 test split was inspected while deciding follow-ups | Weaker than a fresh split. |
| **G2 confirm (fresh split, pre-registered)**: 0 superior; 30/32 equivalent; D slightly worse than E_aug at 100% availability for H30 and H60 | **Confirmatory** | Registered before scoring. Expectations E1-E4 all met (see section 4). Only for the G2 GBM family. |
| Corruption replication (D less damage than A_aug by 0.0003) | **Exploratory-to-replicative** | Replicates in sign over 5 seeds and 2 draws; differences are far below the margin, so the practical conclusion is "negligible". |
| Per-type differences | **Exploratory** | Uncorrected, mixed sign. |
| GRU (original, 1 seed) | **Not interpretable** | Baselines under-optimised. |
| GRU fair-budget comparison (Phase 6) | **Prospective protocol on a reused test split** (see GRU section of the manuscript) | The protocol and the validation-only rule were fixed before any fair-GRU result existed; the G1 test split was reused. |

A stronger **G1** confirmation needs new untouched G1 networks. The G1 generator that produced `holdout_iid` can create further fresh splits with new seeds; the already-trained five GBM bundles could then be scored in about 10-15 min per seed (inference only). It must not be the existing holdout. This was not done in Phase 6 because the G2 fresh split already provides a confirmatory test of the same hypothesis on an independent generator, and because a G1 fresh split is only needed if a reviewer demands confirmation for G1 specifically; it is listed as recommended future work with the pre-registration pattern of `PREREGISTRATION_G2_CONFIRM.md`.

## 3. Nominal versus adjusted p (primary family, 32 cells per results set)
| Results set | Cells | nominal p<.05 (D vs A_aug / D vs E_aug) | Holm-significant | After Holm: superior | inferior ("D slightly worse") | equivalent (TOST, Holm) | inconclusive |
|---|---|---|---|---|---|---|---|
| G1 GBM, 5 seeds | 32 | 1 / 3 | 0 | 0 | 0 | 32 | 0 |
| G2 retrain, 3 seeds | 32 | 5 / 5 | 4 | 0 | 4 (1 vs A_aug, 3 vs E_aug) | 28 | 0 |
| **G2 confirm (fresh)** | 32 | 5 / 4 | 2 | 0 | 2 (both vs E_aug at 100%: H30 +0.00055 adj p .021; H60 adj p .011) | 30 | 0 |
| G2 frozen transfer (distribution shift) | 32 | 3 / 7 | 4 | 2 | 2 | 5 | 23 (not an architecture comparison) |
| GRU original, 1 seed (confounded) | 32 | 16 / 16 | 32 | 32 | 0 | 0 | 0 (not interpretable) |

Notes. (a) All adjusted p-values are Holm over the 32 cells of the set (not over all sets together: sets answer different questions). Across all GBM sets combined there would be 96+ primary cells; the conclusions do not depend on this because the only positive findings are small "D worse" cells. (b) Bootstrap resolution: B = 3000 (G2) / 4000 (G1) gives a floor of 1/B per one-sided p; adjusted p values near .0107 are at that floor. (c) The four G2 retrain "inferior" cells are the only Holm-significant architecture differences in the GBM family; they point against D, are all < 0.6 x delta (CI-based delta_min/delta max 0.83), and are all at full or 75% availability.

## 4. Four-way classification used throughout
1. **Statistically superior/inferior**: Holm-adjusted two-sided p<.05. 2. **Practically meaningful**: 90% CI wholly outside +-delta (never occurred in the GBM family; the original GRU row is excluded as confounded). 3. **Equivalent**: Holm-adjusted TOST p<.05 at the stated margin. 4. **Inconclusive**: none of the above (appears only in frozen G2 transfer, where architecture comparison is not intended).
"Inferior and practically negligible" is a legitimate joint state (statistically detectable and smaller than delta); it is never described as equivalence. Non-significance is never described as equality: only cells with a TOST are called equivalent.

## 5. Margin transport and sensitivity
The G1 margin is applied unchanged to G2 and GRU. Applying the same rule to G2 validation (`margin_derivation.py`, `margin_g2.json`) gives larger margins (H7 .00126, H14 .00248, H30 .00565, H60 .01349), because failure-aware training is worth more log loss per sensitivity point on G2; the G1 margin is therefore the stricter choice on G2. At the G2-native margin, CI-based equivalence (unadjusted) holds in 32/32 cells for G2 retrain and G2 confirm. The margin is an operational anchor at one alert rate and one metric; it is not a universal constant, and a different alert budget would change it.

## 6. Pre-registered expectations on the fresh G2 split
E1 no cell superior: **met** (0). E2 D slightly worse at 100% availability, positive and below delta: **met** (D-A_aug +0.00034 at H30, D-E_aug +0.00055; two cells Holm-significant). E3 equivalent at 50% and 25%: **met** (all 16 such cells equivalent). E4 at least 24/32 equivalent: **met** (30/32). One mild deviation to report: the G2 confirm CI for D-A_aug at 50% (H30) is [-0.00074, -0.00001], i.e. D marginally better, which is detectable only before Holm correction; it does not change the conclusion.
