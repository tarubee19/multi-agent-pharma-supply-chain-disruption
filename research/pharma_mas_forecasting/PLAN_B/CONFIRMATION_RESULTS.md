# Plan B — Confirmation results (`planb_confirm`)

Status: **final for the pre-registered confirmation. Outcome B.** No further experiments were run.

## 1. Frozen protocol (summary)
Full text and hashes: `CONFIRMATION_PROTOCOL.md` (committed in `8065b56` before `planb_confirm` was opened). Frozen: specialist selections (`selection.json`), team selections, Arm M profile, scenarios (avail100/75/50/25, deg25/50/75, compound down_external/compliance/internal), seeds 2–5, training on G2 `train` only, scenario seeds as in the pilot, practical margin δ = 0.00173 log-loss (mean of Plan A's frozen G1 margins). Primary family (Holm, 4 contrasts): {S-fixed individual team, S-random individual team} × {`A_S_aug`, `E_S_aug`}; endpoint = mean log loss over 4 horizons × 10 scenarios. `confirm2`, G1 test and `holdout_iid` were not used. Nothing was tuned on confirmation data.

Deviation log (code bug only, no protocol change): the first scoring attempt for seeds 2 and 3 crashed with a `NameError` (a comment in `team_compare.py` swallowed the `groups` assignment) before any score was produced; the comment was moved (commit `c0cbc54`) and scoring rerun. A container restart interrupted seed 5; the pipeline was resumed (existing bundles reused, steps are deterministic and independent). Seed 2 reuses Plan A's deterministic G2 bundles; seeds 3–5 were trained fresh with the unchanged Plan A scripts.

## 2. Results (400 held-out networks, 4 seeds; mean log loss, lower is better)
| model | ALL | feed outage | within-feed degradation | compound (held out) |
|---|---|---|---|---|
| clean team (= Plan A D) | .16223 | .15967 | .16973 | .15813 |
| Arm M | .16740 | .17208 | .16954 | .15901 |
| fixed_individual | .16056 | .16014 | .16294 | .15872 |
| random_individual | .15993 | .15986 | .16155 | .15839 |
| fixed_common_f50 | .16074 | .16032 | .16316 | .15889 |
| random_common_R2 | .16007 | .16002 | .16172 | .15850 |
| A_aug | .15981 | .15938 | .16214 | .15806 |
| E_aug | .15967 | .15925 | .16199 | .15792 |
| **A_S_aug** | **.15939** | .15946 | .16049 | .15819 |
| **E_S_aug** | **.15928** | .15938 | .16031 | .15812 |

Between-seed SD is ≤ 0.0002 for all but Arm M (0.001). Per-seed values, AUROC(H30), ECE(H30) and all contrasts: `results/confirmation/confirmation_tables.md`, `confirmation_contrasts.csv`.

## 3. Primary family (paired differences, team − matched centralised; negative = team better)
| contrast | diff [95% CI] | seeds | class |
|---|---|---|---|
| fixed_individual − A_S_aug | +.00117 [+.00098, +.00136] | +.00107/.00112/.00119/.00129 | equivalent within ±δ (detectable, negligible) |
| fixed_individual − E_S_aug | +.00128 [+.00109, +.00146] | all positive | same |
| random_individual − A_S_aug | +.00054 [+.00036, +.00073] | all positive | same |
| random_individual − E_S_aug | +.00065 [+.00048, +.00083] | all positive | same |

Neither team is superior to either matched centralised baseline (the matched centralised models are nominally better in every seed, by amounts below the practical margin). Holm-adjusted equivalence p = 0.001 for all four. "Equivalent" means within the frozen margin δ, not identical; the differences are consistently signed. With the larger G2-native margin (0.0057) the conclusion is unchanged.

## 4. Secondary and descriptive findings
- **Masking helps the specialists (confirmed).** Within-feed degradation, vs clean team: fixed_individual −.00678 [−.00743, −.00616]; random_individual −.00818 [−.00906, −.00733], both beyond δ in all seeds. Overall random_individual vs clean −.00230 (beyond δ); fixed_individual −.00167 (CI beyond −δ not excluded; inconclusive by rule). Calibration under degradation improves (ECE .0193 → .0035–.0090).
- **Cost on other scenarios:** masked teams are slightly worse than clean under feed outages (+.0002 to +.0005) and compound outages (+.0003 to +.0006), within δ.
- **Individual vs common masking:** individual optimisation gains ≤ .0002 (fixed vs f50, random vs R2); statistically detectable, practically negligible.
- **Random vs fixed:** random_individual is better than fixed_individual by .0006 overall (.0014 under degradation), below δ overall.
- **Matched centralised vs original augmented:** `A_S_aug`/`E_S_aug` beat `A_aug`/`E_aug` by .0004 overall and .0016 under within-feed degradation, so unit-level masking helps centralised models too.
- **Within-feed degradation (secondary family):** fixed_individual is INFERIOR to both matched centralised models beyond δ (+.0025/+.0026); random_individual is within δ (+.0011/+.0013).
- **Arm M** (coordinator-level availability masking) is worse than every specialist-masked team on feed outages (+.012) and overall; it should not be pursued.
- **AUROC(H30):** matched centralised .661 vs random_individual .656, fixed_individual .653, clean .647 (secondary).

## 5. Interpretation: outcome B
Training-time masking of heterogeneous specialists improves robustness to within-feed degradation, and individually chosen masking is marginally better than common masking, but equally masking-trained centralised models are as good or slightly better. The finding supports **training-time missingness augmentation** as useful, not a multi-agent advantage. Outcome A is not supported; the result is not inconclusive (all four primary contrasts resolve to equivalence within δ).

## 6. Limitations
Synthetic G2 data only; degradation masks are in-distribution (same family as training), compound outages and silent corruption untrained; meta-model trained on clean specialist outputs; the practical margin δ derives from Plan A G1 results (retrospective relative to this study); four seeds make seed-resampling uncertainty coarse (per-seed values reported; all signs consistent); raw uncalibrated probabilities; no real-world or hospital-readiness or auditability claim; absolute AUROC is modest (~0.65).

## 7. Status
Stopped here as instructed. Option (c), new architectures and further experiments were not started; awaiting approval.
