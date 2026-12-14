# Claims register (each claim ↔ evidence; nothing here is real-world)
| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | Centralised LR/LGBM reproduce Phase 3 skill on the 150 features; LGBM best on log loss | E1 table, EXPERIMENT_LOG | supported (test split; seed 0) |
| C2 | With complete information, no agent architecture beats a centralised LightGBM; D ≈ A ≈ E | test + holdout paired CIs include 0 | supported |
| C3 | Individual specialists are much weaker than the pooled model | arch_metrics B_* | supported |
| C4 | Learned fusion beats untrained mean fusion; GBM stacker > LR stacker | arch_metrics, paired_test | supported |
| C5 | Coordination features (corroboration/contradiction/staleness/missingness) add ≤0.0005 log loss over a GBM stacker | D−C3 test (Holm p≈.02 at H≥14) and holdout; ablations ≤0.0002 | supported but practically negligible |
| C6 | When specialists become unavailable, failure-aware training is what protects performance; the agent decomposition adds little beyond a failure-aware centralised model | E7 test + holdout (D−A_aug −0.0001…−0.0008) | supported |
| C7 | Bounded follow-up is not cost-effective for accuracy here (validation optimum is always full consultation) | budget sweep | supported (this benchmark only) |
| C8 | Contradiction detection gave no measurable forecasting benefit under strong decoy injection | E8/E8b | supported (one injection design) |
| C9 | Architectures do not differ OOD; severe-shift under-prediction persists for all | OOD table | supported |
| C10 | Early-warning recall at a 5% budget (~45% of onsets at 60 d, median lead ~30 d) is the same for A, D, E | E12 test + holdout | supported |
| NOT CLAIMED | LLM coordination (not run); operational value (E13 not run); any real-world or hospital-readiness effect; superiority of the proposed architecture | — | — |

## Added in Phase 2 (verified on test, 5 seeds)
- SUPPORTED: Under 50–75% persistent failures, D and failure-trained centralised models beat clean-trained centralised/single-agent models by 0.0014–0.0051 log loss (5/5 seeds, CI excludes 0).
- STATISTICALLY INDISTINGUISHABLE: D vs failure-trained centralised A_aug at q=.25–.75 and under compliance/internal structured failures; D vs F at q=.75.
- NEGATIVE: D is not better than A/A_aug under complete information (D−A +0.00003…+0.00037; tiny); A_aug beats D when weather+logistics are down (≤0.00035).
- CORRECTED: "API shortage AUROC below chance" → pooled artefact; tier-matched AUROC 0.60–0.62 (val). Real limit: no operational/leading signals for API nodes.
- NOT CLAIMED: multi-agent superiority; real-world validity; novelty (literature check incomplete); LLM coordinator benefit (E6 not run, deferred, see D17).

## Phase 3 claims (verified, test, 5 seeds)
- SUPPORTED: failure-trained single agent (E_aug) ≈ failure-trained centralised model (|Δ|≤0.00014 log loss); the single agent's robustness gain (−0.0013…−0.0062 vs clean-trained) is from failure-aware training.
- SMALL/UNCERTAIN: D beats E_aug by ≤0.00033 log loss at ≥50% failures (mostly CIs touching 0); D worse by ≤0.0002 at complete info or external-feed loss.
- NOT SUPPORTED: advantages of decomposition in provenance accuracy (73.6% vs 74.4%), corroboration-conditioned precision (higher corroboration → lower precision), failure isolation (flagged or silent).
- SUPPORTED (qualitative): native per-specialist auditable findings; no re-training per failure pattern.
- Do not claim: multi-agent superiority; literature novelty; E6 benefit.

## FINAL claim register (supersedes earlier wording where they conflict)
| Claim | Status | Evidence |
|---|---|---|
| D ≥ matched failure-trained comparators in accuracy | NOT SUPPORTED | 0/32 Holm-significant; 31/32 equivalent (±0.5%); max diff .00035 |
| D ≡ A_aug ≡ E_aug within 0.5% log loss, 100–25% availability, H 7–60 | SUPPORTED (exploratory margin) | results/final/paired_contrasts.csv |
| Failure-aware training explains robustness | SUPPORTED | A_aug−A, E_aug−E −0.002…−0.006, 5/5 seeds |
| D beats clean-trained A/E under failures | TRUE BUT NOT A MULTI-AGENT CLAIM | same size as A_aug−A / E_aug−E |
| D worse than A with complete info | WEAK (+0.0003, uncorrected, CI excludes 0 at H=30) | reference contrast |
| Coordinator features beat late fusion F | SUPPORTED (small) | D−F −0.0003…−0.0004, 5/5 seeds |
| Provenance accuracy / deletion faithfulness advantage | NOT SUPPORTED (equal) | P1/P2 equivalent definitions, common rows |
| Corroboration indicates reliability | NOT SUPPORTED (inverse) | P3 |
| Silent-corruption isolation advantage | HYPOTHESIS (mixed, unreplicated) | P4b |
| Native auditable per-feed findings / no retraining per failure pattern | QUALITATIVE | architecture |
| API-shortage <0.5 AUROC is inverse skill | FALSE (pooling artefact; tier-matched .60–.62) | Task 4 |
| Novelty of the research question | NOT ESTABLISHED | literature verification blocked |
| E6/extra agents help | NOT TESTED, deferred | D17/D21 |

## Phase 5 claims (evidence -> results/final/*)
- C-G2: G1 conclusion reproduces on retrained G2 (3 seeds): D never superior to A_aug/E_aug; 28/32 equivalent, 4/32 D slightly worse (< margin). Evidence: g2_retrain_contrasts.csv. SUPPORTED.
- C-G2T: Frozen G1->G2 transfer fails (AUROC ~0.52-0.56): distribution shift, not architecture. Evidence: g2_frozen_consolidated.csv. SUPPORTED, not an architectural claim.
- C-GRU: GRU family INCONCLUSIVE (1 seed; failure-trained centralised GRU under-optimised, A_aug worse than A at 100%). No claim of multi-agent superiority. Evidence: gru_contrasts.csv.
- C-CORR: D pooled corruption damage lower by ~0.0003 (< margin), feed-dependent (weather worse). Evidence: corruption_replication.csv. SUPPORTED, practically negligible.
- C-TYPE: type heterogeneity mixed in sign, exploratory; no type-specific claim.
- C-MARGIN: delta derived on G1 validation (margin.json); benchmark-specific, not universal; fixed after Phase 3 test contrasts were seen.
- NOT CLAIMED: novelty; real-world/hospital readiness; GRU-family architectural conclusion.

## Phase 6: fair-budget GRU (3 seeds) and evidence audit
See docs/PHASE6_FINAL_SUMMARY.md, docs/EQUIVALENCE_AUDIT.md, results/final/grufair_*.csv, results/final/equivalence_audit*.csv, manuscript 5.7b. Fair GRU: D vs A_aug 15/16 superior-negligible, vs E_aug 14/16 equivalent; no practically meaningful difference; reused G1 test split.
