# Pre-registration: confirmatory equivalence analysis on a fresh G2 split (written BEFORE any model was scored on it)

Status at time of writing: the split `data/g2/confirm.parquet` (400 networks, generator seed 20260404, `src/generator2/gen2.py confirm 400 20260404`) has been generated and has not been opened for scoring.
No model has been scored on it. This file is committed to git before the evaluation is run; the commit order is the evidence.

## Why
The G1 equivalence claims (margin chosen, and primary family chosen, after test contrasts had been seen) are retrospective. The G2 retrain contrasts used a frozen margin and family but share a test split that was
looked at while deciding follow-up analyses. This split gives one genuinely confirmatory test of the G2 GBM comparison. The frozen G1 holdout (`holdout_iid`) is NOT touched.

## Models (frozen; nothing is refitted, tuned or recalibrated on the confirm split)
G2-retrained GBM bundles for training seeds 0, 1, 2 (`g2_arch_bundle*.joblib`, `g2_e_aug_seed*.joblib`); calibrators fitted on G2 validation exactly as in `multiseed_eval.py`.
Scenarios: persistent random failures q = 0, .25, .5, .75 (availability 100/75/50/25%), evaluation seed 5000+SEED as before.

## Hypotheses and primary family
Primary family = D vs A_aug and D vs E_aug, 4 availabilities x 4 horizons = 32 contrasts; Holm correction over the 32; two-way (seed x network) bootstrap, B = 3000, log loss.
Margin delta_H = frozen G1-validation values (`results/final/margin.json`: H7 .00064, H14 .00135, H30 .00179, H60 .00316). Secondary (declared now): G2-native margins from the same rule on G2 validation (`results/final/margin_g2.json`).
Equivalence: bootstrap TOST (90% CI inside +-delta, Holm-adjusted p < .05). Superiority/inferiority: Holm-adjusted two-sided p < .05. Practical significance: 90% CI wholly outside +-delta.
Pre-stated expectations (from the exploratory G2 test split; failing them counts against the claim, not as a nuisance): (E1) no cell is superior; (E2) D is slightly worse than A_aug/E_aug at 100% availability (positive differences, below delta);
(E3) differences at 50% and 25% availability are equivalent; (E4) at least 24/32 cells are classified equivalent at the G1 margin. The claim "D is equivalent to failure-aware centralised learning on G2" is considered
confirmed only for cells meeting the equivalence rule; cells that are inferior/inconclusive are reported as such.

## Not done / not claimed
No re-tuning, no new architectures, no change of family or margin after viewing results. Any deviation will be listed in the results as a deviation.
