# Experiment log

## E1 — centralised ML baselines (run 2026-12-13, `experiments/baselines/e1_centralised.py`)
Train 2000 networks (biweekly rows), calibration chosen on val (raw kept for every model/horizon), reported on `test` (400 networks), model seed 0.
Output: `results/baselines/e1_metrics.csv` (all splits incl. OOD; per-row predictions kept locally in `data/cache/e1_preds.joblib`, not committed).

Test log loss / AUROC (H=7,14,30,60):
| model | log loss | AUROC |
|---|---|---|
| LightGBM | .0369 .0664 .1236 .2111 | .737 .715 .698 .684 |
| Logistic | .0371 .0669 .1243 .2120 | .730 .710 .691 .678 |
| Random forest | .0376 .0675 .1253 .2139 | .722 .706 .693 .679 |
| XGBoost (untuned) | .0392 .0684 .1239 .2113 | .692 .695 .695 .683 |
| GRU (4 biweekly snapshots) | .0378 .0680 .1263 .2154 | .719 .702 .683 .668 |

Reading: logistic AUROC matches the published Phase 3 numbers (0.731/0.711/0.691/0.678), so the pipeline is reproduced. LightGBM is
the strongest centralised model on log loss at all horizons; the GRU adds nothing over snapshot features. XGBoost was not tuned and
overfits badly at H=7 (AUPRC 0.034): treat it as a weak baseline, not as evidence about XGBoost. No paired CIs yet for E1.
Caveat: `test` was used in earlier phases for other models; no choice here was made on it.
