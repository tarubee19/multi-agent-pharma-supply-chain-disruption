# TEAM_COMPARISON (pilot: G2 `planb_pilot`, 400 networks, 2 seeds; selection on G2 val only)

All numbers: raw-probability log loss, mean over horizons 7/14/30/60 and over seeds 0, 1. Lower is better. Differences A − B; negative means A is better. CIs are 95% network-bootstrap (1000 resamples); **seed variation is not resampled (2 seeds), so CIs are descriptive, not confirmatory**. Full tables: `results/pilot/pilot_tables.md`, `pilot_pairs.csv`, `pilot_scores.csv`.

## Team search (validation only, frozen before `planb_pilot` was scored)
Rule: J = mean of the two largest scenario losses over 7 validation scenarios {avail 100/75/50/25, within-feed degradation f=.25/.5/.75}; least-masked team within one paired SE of the best; clean kept if the gain is below one SE. Compound outages and silent corruption were not used. 10 S-fixed-family teams (clean, 3 common-f, individual, 5 one-at-a-time swaps back to clean; weather is already clean so it has no swap) and 4 S-random teams (common R1/R2/R3, individual): all within the cap of 12 per arm. Complete list and J: `results/pilot/team_candidates.json`, `team_selection_table.csv`.

| Family | Selected | Val J | Clean team J | Best common-level team J |
|---|---|---|---|---|
| S-fixed | fixed_individual | 0.17392 | 0.18267 | fixed_common_f50 0.17412 |
| S-random | random_individual | 0.17208 | 0.18267 | random_common_R2 0.17213 |

On validation the individual team beat the best common-level team by only 0.0002 (S-fixed) and 0.00005 (S-random), i.e. the individual-vs-common margin is tiny.

## Pilot results (planb_pilot), mean log loss
| Model | clean/complete | feed outage (avail 100–25) | within-feed degradation (f=.25/.5/.75) | compound outage (held out) | all 10 scenarios |
|---|---|---|---|---|---|
| clean team (= Plan A D, exact replication) | 0.15855 | 0.16356 | 0.17523 | 0.16212 | 0.16663 |
| Arm M (coordinator-level control) | 0.15857 | 0.17331 | 0.17524 | 0.16265 | 0.17069 |
| fixed_common_f50 team | 0.15942 | 0.16437 | 0.16829 | 0.16306 | 0.16515 |
| **fixed_individual team (S-fixed)** | 0.15911 | 0.16403 | 0.16810 | 0.16277 | 0.16487 |
| random_common_R2 team | 0.15886 | 0.16387 | 0.16625 | 0.16248 | 0.16417 |
| **random_individual team (S-random)** | 0.15874 | 0.16374 | 0.16616 | 0.16238 | 0.16406 |
| A_aug (Plan A, feed-outage-trained) | 0.15826 | 0.16361 | 0.16694 | 0.16232 | 0.16422 |
| E_aug (Plan A) | 0.15803 | 0.16346 | 0.16682 | 0.16218 | 0.16409 |
| **A_S_aug (matched centralised, feed + within-feed)** | 0.15832 | 0.16364 | 0.16505 | 0.16244 | 0.16370 |
| **E_S_aug (matched centralised)** | 0.15814 | 0.16358 | 0.16485 | 0.16237 | 0.16360 |

Replication check: `clean` team (Plan B pipeline) vs Plan A D: difference 0.00000 in every scenario group, confirming the adapter is faithful.

## Key paired contrasts (all 10 scenarios; within-feed degradation in brackets)
| A vs B | all scenarios | within-feed degradation |
|---|---|---|
| fixed_individual vs clean team | −0.00176 [−0.00192, −0.00159] | −0.00713 |
| random_individual vs clean team | −0.00257 [−0.00281, −0.00232] | −0.00908 |
| fixed_individual vs best common (f50) | −0.00028 [−0.00034, −0.00022] | −0.00019 |
| random_individual vs best common (R2) | −0.00011 [−0.00015, −0.00007] | −0.00009 |
| random_individual vs common R1 | −0.00003 [−0.00007, +0.00001] | −0.00010 |
| random_individual vs fixed_individual | −0.00082 [−0.00093, −0.00071] | −0.00194 |
| fixed_individual vs Arm M | −0.00582 | −0.00714 |
| random_individual vs A_aug | −0.00016 [−0.00030, −0.00004] | −0.00078 |
| random_individual vs E_aug | −0.00003 [−0.00015, +0.00009] | −0.00067 |
| **random_individual vs A_S_aug (matched)** | **+0.00035 [+0.00021, +0.00049]** | **+0.00111** |
| **random_individual vs E_S_aug (matched)** | **+0.00046 [+0.00033, +0.00060]** | **+0.00130** |
| fixed_individual vs A_S_aug / E_S_aug | +0.00117 / +0.00128 | +0.00305 / +0.00325 |

Under non-degraded conditions the masked-trained teams are slightly **worse** than the clean team: clean/complete +0.00056 (S-fixed) and +0.00019 (S-random); feed outages +0.00047 / +0.00018; compound outages +0.00065 / +0.00026 (all CIs exclude 0, seeds agree in sign).

## Interpretation (pilot, two seeds; no confirmation)
1. **Specialist masking helps where the masking exists**: under within-feed degradation, both individually selected teams improve on the clean team by 0.007–0.009 log loss. Effects of that size dwarf every other difference in this study.
2. **Individual vs common**: the individually selected team beats the best common-level team only by 0.0001–0.0003 (S-random vs common R1, the CI includes 0). That is far below the Plan A practical margins and would not survive a seed-variation-aware analysis; there is no practical evidence that individual optimisation beats a well-chosen common level.
3. **Fair centralised comparison**: against the unmatched Plan A A_aug/E_aug, random_individual wins in degradation (−0.0007 to −0.0008) but this comparison is unfair (those models never saw within-feed masking). Against the **matched** A_S_aug/E_S_aug, the multi-agent team is **worse** under degradation (+0.0011 to +0.0013), worse on all scenarios (+0.00035 to +0.00046), and slightly worse elsewhere (clean/complete +0.0004 to +0.0006; feed outages +0.0001 to +0.0002, CIs partly include 0). The matched centralised models gain 0.0019–0.0020 from the same exposure. The architectural advantage claim therefore does not survive the matched comparison in this pilot.
4. **Arm M** (coordinator-level only) is not an effective control here: it matches D except under 25% availability, where it degrades (0.2039 vs 0.1694 log loss in that scenario) — a negative result for its selected profile.
5. **Held-out compound outages**: random_individual is within ±0.0002 of the matched centralised comparators (CIs include 0); S-fixed is worse by 0.0003–0.0004. No advantage.
6. **AUROC (H30)** follows the same ordering under degradation, e.g. deg75: random_individual 0.625, A_S_aug 0.630, E_S_aug 0.633, clean 0.583.

## Limitations specific to the team comparison
Two seeds; one synthetic generator (G2); within-feed degradation is the same mask family used in training (in-distribution), so the degradation gains are an upper bound on robustness to unseen failure patterns; raw (uncalibrated) probabilities throughout; Plan A's b* reused without re-search; the meta-model is trained on clean specialist outputs, so degraded inputs reach it only through specialist behaviour; matched centralised comparators received a fixed 6-copy mixture and no search (the specialists received a validation search), which if anything favours the multi-agent side.

---
## Update after the pre-registered confirmation (`planb_confirm`, seeds 2–5)
The confirmation resolved to **outcome B** (see `CONFIRMATION_RESULTS.md`). Specialist-level masking improves the team under within-feed degradation (random_individual −.0082, fixed_individual −.0068 vs the clean team; beyond the practical margin δ=.00173), but the equally masking-trained centralised models `A_S_aug` (.15939) and `E_S_aug` (.15928) are slightly better than random_individual (.15993) and fixed_individual (.16056) overall; differences (+.0005 to +.0013) are within δ in the primary family and consistently signed across seeds. Individual vs common masking gains are ≤.0002 (negligible). Arm M is worse. The pilot's expectation (B) was confirmed; no multi-agent architectural advantage is claimed. Decision: do not continue to the reliability-aware coordinator on this hypothesis; any further step requires your approval.
