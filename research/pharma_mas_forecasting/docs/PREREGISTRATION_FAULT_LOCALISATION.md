# Pre-specification: silent-feed fault localisation (written and committed BEFORE any localisation result exists)

**Question.** When one feed is silently corrupted (availability flag still 'available'), can an architecture's own diagnostics name the corrupted feed more often than the diagnostics of the failure-trained centralised models? This is an *operational-diagnostics* question, separate from the predictive question already answered.

**Data and models.** G1 TEST split (reused in earlier phases; this is NOT an independent confirmation), frozen G1 bundles for training seeds 0, 1, 2 (A_aug, D) and the matching E_aug bundles. No retraining, no tuning, final holdout untouched. Horizon H=30 for scores.

**Ground truth.** Each test network is assigned one corrupted feed (uniform over the 6 feeds; fresh draw per seed) and ALL its rows have that feed corrupted by one mechanism: shuffle (rows permuted among networks assigned the same feed), additive noise 2 sd (validation sd), stuck-at-validation-median (same operators as `corruption_replication.py`). One corrupted table per mechanism; every method scores the same table.

**Equal information.** Every method sees only the corrupted table (and validation data for standardisation). No method is told the feed, the mechanism or which networks are corrupted.

**Diagnostic statistics (each yields a 6-vector per network; prediction = argmax of |z|).** Row-level raw quantity per feed j is averaged over the network's rows, then standardised with mean/sd over validation networks of the same quantity on the clean validation table.
1. `D_native`: |logit of specialist j - mean logit of the other five specialists| (specialist-vs-coordinator disagreement; available without extra forward passes).
2. `X_occl` for X in {A_aug, E_aug, D}: |logit p_full - logit p_without_j|, the identical post-hoc occlusion rule for every model (six extra forward passes). `D_occl` allows a same-rule comparison with the centralised models.
3. `input_only` (no model): mean |z| of the feed's continuous columns relative to validation median/sd. A reference showing whether a model is needed at all (it cannot see shuffles by construction).
4. Chance: top-1 = 1/6, top-2 = 1/3.

**Metrics.** Top-1 and top-2 localisation accuracy per network, by mechanism and pooled over mechanisms and seeds. Cost: number of forward passes per query and measured seconds.

**Primary comparisons (family of 2, Holm).** Pooled top-1: D_native - A_aug_occl and D_native - E_aug_occl. Secondary (reported, not corrected as a family): same-rule D_occl - A_aug_occl / E_aug_occl; every statistic vs chance and vs `input_only`; per mechanism.
**Inference.** Network-level paired bootstrap (B=2000) over the 400 test networks, accuracies averaged over the three seeds inside each resample (network assignments differ by seed). 95% CI. Practical threshold for "meaningful difference": 5 percentage points top-1, stated as a convenience threshold with no empirical derivation; verdicts: D better / D worse if Holm-adjusted CI excludes 0 and |diff| > 5 pp is reported as meaningful; equivalence is NOT claimed unless the 90% CI lies within +-5 pp.

**Interpretation rules fixed in advance.** (a) A D advantage under `D_native` that disappears under `D_occl` reflects the diagnostic, not the model: it supports 'native per-feed diagnostics are cheaper', not 'D is more accurate'. (b) If `input_only` matches or beats all models, the models add no localisation value over a trivial check. (c) No claim of human auditability. (d) Null results are reported as such.

**Cost estimate.** Inference only: per seed 3 mechanisms x (1 specialist-cache pass + 7 scorings per model) + validation; about 10-25 min per seed on 4 cores.
