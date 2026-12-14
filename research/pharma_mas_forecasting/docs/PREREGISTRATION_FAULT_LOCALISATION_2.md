# Addendum 2 (follow-up to the first fault-localisation run; written and committed BEFORE the new diagnostics are run)

**Why.** The first run (`PREREGISTRATION_FAULT_LOCALISATION.md`) compared D's *native* specialist-disagreement diagnostic with the centralised models' *post-hoc occlusion*, so mechanism and architecture were confounded (D's own occlusion scored only .491). This addendum asks whether a comparably cheap *native* diagnostic exists for A_aug and E_aug, and whether D's advantage is due to specialist disagreement specifically. **Status of evidence:** the new diagnostics are defined after the first result was seen, so this follow-up is exploratory/retrospective in the sense of the chronology rules in `EQUIVALENCE_AUDIT.md`; it uses the same reused G1 test split and the same three frozen seeds. No retraining, no new architecture, holdout untouched.

**Same corrupted networks.** Corruption code and random streams are copied unchanged, so the injected feed, mechanism and corrupted table for every (seed, mechanism, network) are identical to the first run; the script asserts that the ground truth equals the first run's CSV.

**Information.** Every method sees only the corrupted table plus clean validation data for standardisation. No method is told the feed, mechanism or which networks are corrupted.

**Methods (each gives a 6-vector per network; prediction = argmax |z|, z standardised on clean validation networks).**
- `D_disagree` (first run's `D_native`): |logit specialist_j - mean logit of other five specialists|. Uses the specialist outputs D computes anyway.
- `D_own`: |logit specialist_j| drift without the leave-one-out comparison (isolates disagreement from per-specialist drift).
- `A_aug_shap_abs`, `E_aug_shap_abs`: |sum of TreeSHAP contributions of feed j's columns| from the model's own booster(s), one `pred_contrib` pass (a centralised model's native per-feed attribution).
- `A_aug_shap_dis`, `E_aug_shap_dis`: the centralised analogue of disagreement, |c_j - mean_{k!=j} c_k| on those group contributions.
- `X_occl` (A_aug, E_aug, D): common post-hoc occlusion (unchanged).
- `input_only`: model-free drift check (unchanged).
E_aug uses the deep-view fold boosters of its all-feature agent (its meta layer is not attributed; disclosed). A_aug uses its failure-trained booster at H=30.

**Primary contrasts (pooled top-1 over mechanisms and 3 seeds; Holm over 2).** D_disagree minus the better (by pooled top-1) of {shap_abs, shap_dis} for A_aug, and likewise for E_aug. Choosing the better centralised variant on the test data favours the centralised models, which is the conservative direction for any D advantage claim. Practical threshold 5 pp (convenience value, as before).
**Secondary / descriptive.** D_disagree - D_own (is disagreement specifically responsible?), per-mechanism contrasts, top-2, per-feed recall, confusion matrices, latency (seconds per 1000 rows for each diagnostic, measured on the shared 4-core container, orders of magnitude only).

**Interpretation rules fixed in advance.** (a) If a centralised native diagnostic matches D_disagree within 5 pp, the advantage is a property of the diagnostic mechanism available to any model, not of decomposition. (b) If D_disagree beats both but D_disagree - D_own is also large, specialist disagreement is the active ingredient; if D_own matches D_disagree, specialist outputs (drift) rather than disagreement are. (c) Operational superiority is claimed only if D beats comparably cheap centralised diagnostics in at least the pooled primary contrasts and the advantage is not restricted to one mechanism. (d) No human auditability claim.
