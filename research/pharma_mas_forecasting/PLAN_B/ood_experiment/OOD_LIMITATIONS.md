# OOD experiment — limitations

1. **Synthetic data.** All results are on the G2 generator. They say nothing about real pharmaceutical supply chains or hospital use.
2. **Degradations are feature-level approximations.** The G2 table holds only trailing summaries at 14-day snapshots, no raw readings. Stale = whole-snapshot lag of 14/28/56 days of selected units; noise perturbs only `last` (and `d30`), not means/trend; bias is an exact affine map of level statistics. Real feed lags or sensor errors would differ.
3. **Only three mechanism families, a few severities, chosen by me before scoring.** Absence of benefit for stale/bias/noise does not generalise to other value-based failures; benefit for correlated failure does not generalise to all unseen disruptions.
4. **Mechanism A is still missingness.** It differs from training masks in correlation structure and extent (several specialists exceed the training maximum of hidden units in 15–42% of networks), but uses the same NaN channel. It tests transfer within the missingness family only.
5. **Margins are not native.** δ_retro = 0.00173 comes retrospectively from Plan A G1; δ_G2 = 0.0057 is a G2-derived mean over horizons. The key correlated-failure benefit flips from "superior" to "inconclusive" between them at q40. Neither is a clinically or operationally grounded threshold.
6. **Four seeds, one evaluation population (400 networks).** Seed-level resampling in the bootstrap is coarse; seed SDs are small but seed variation covers only retraining of the same architecture, not different data-generating settings.
7. **Matched-centralised comparison is limited to the frozen models** (A_S_aug, E_S_aug) with frozen confirmation-fitted team meta. No re-tuning was done, so each family is evaluated at the configuration chosen for within-feed degradation, not optimised for these mechanisms.
8. **Calibration diagnostics** use a logistic recalibration on H30 only and ECE with 10 bins on a ~5% event; they are descriptive.
9. **Process notes.** The evaluation parquet was committed (60 MB). I glimpsed seed-5 partial losses in a log before analysis; design and rules were frozen earlier and not altered. Holm family size for secondary contrasts was mis-stated in the design (55 vs the actual 50).
10. **Primary metric is log loss.** AUROC/Brier/calibration agree in direction but were not part of the Holm family.
