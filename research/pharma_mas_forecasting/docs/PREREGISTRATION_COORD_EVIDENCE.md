# Pre-registration: does coordinator-aggregated specialist evidence add information to a failure-aware centralised model?
Written and committed BEFORE any model of this experiment is trained or scored. Split `confirm2` (G2, 400 networks, generator seed 20260505) generated and unopened at the time of writing.

**Question.** D's meta-model uses only coordinator features; A_aug uses only raw features. If decomposition adds value, giving a strong failure-aware centralised model the coordinator's evidence should help; if it does not, the centralised model already contains the information.

**New models (all failure-trained, identical augmentation q in {0,.2,.4}, identical training rows, identical learner and hyper-parameters as A_aug; no tuning).**
- `AC_logit`: A_aug features (150 raw, masked by availability) + specialist logits (OOF at train, as D) + availability flags (late-fusion evidence only).
- `AC_full`: A_aug features + the full coordinator feature set at D's already-chosen follow-up budget b* (corroboration, contradictions, staleness, missingness, follow-up). b* is read from the existing bundle; nothing is re-selected.
Reused comparators (existing frozen results, same eval availability draws 5000+SEED, same calibration rule fitted on validation): A, A_aug, E_aug, D, F(C3), C1.
OOF specialist outputs for training come from the existing bundles (`sysm.oof`); no agent is refitted, so training data and specialists are identical to D's.

**Data.** G1: five training seeds (0-4), test split (reused in earlier phases: *development evidence*, not confirmation; holdout untouched). G2: seeds 0-2 bundles from `g2_retrain`, evaluated on the fresh `confirm2` split (scored once, confirmatory for this question) and also on the G2 `test` split (development).
**Availability / horizons.** 100/75/50/25% x H 7/14/30/60, persistent per-network failures as in all earlier sets.

**Primary family (Holm over 32 contrasts per results set).** (P1) AC_full - A_aug (does coordinator evidence add information to the centralised model?); (P2) AC_full - D (does D lose information by not seeing raw features?). **Practical margin:** the existing frozen G1-validation margin `results/final/margin.json` (delta_H: H7 .00064, H14 .00135, H30 .00179, H60 .00316), fixed before this experiment; for G2 the frozen G1 margin is primary and the G2-native `margin_g2.json` is secondary. Equivalence by bootstrap TOST, superiority by Holm two-sided p, exactly as in `generalisation_analysis.py` (two-way seed x network bootstrap, B=3000).
**Secondary (reported, Holm within their own family of 32).** AC_logit - A_aug; AC_full - AC_logit (coordination functions beyond specialist logits); AC_full - E_aug; D - A_aug (replication).
**Metrics.** Primary: log loss after the same validation calibration used for all architectures; also Brier, AUROC, AUPRC, and reliability (ECE, 10 equal-mass bins) for the 100% and 50% scenarios at H30.

**Decision rules (fixed now).** Coordinator evidence "adds information" only if AC_full - A_aug is Holm-significant AND the 95% CI lies beyond -delta in at least one availability level on the confirm2 split, and the sign is the same on G1. "No added information" requires equivalence (TOST) in the cell. A statistically significant gain smaller than delta is labelled practically negligible. Non-significance is never read as equivalence. Results on G1 test are labelled development/retrospective; results on `confirm2` are confirmatory for the G2 conclusion only; no cross-generator claim beyond replication is made.
**Cost.** Training: 2 extra GBMs x 4 horizons per seed on the existing OOF features (about 10-25 min/seed, no agent refits); evaluation about 10 min/seed. Total about 2-3 h for 8 seeds on 4 cores.
**Stopping rule.** One run per seed; failures are reported, not substituted; no variant is added after seeing results.
