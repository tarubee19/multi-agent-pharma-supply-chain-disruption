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
