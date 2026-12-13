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

## E2–E5, E10, E11 (clean data, all specialists available) — `e2_e5_evaluate.py`, `results/architectures/arch_metrics.csv`
Test log loss (H=7/14/30/60): A .0369/.0664/.1236/.2111; E (single agent) .0370/.0666/.1237/.2113; D (coordinated, b*=6 at every horizon)
.0370/.0666/.1239/.2115; C3 GBM stacker .0371/.0669/.1243/.2119; C2 logistic stacker .0376/.0677/.1256/.2140; C1 mean-logit .0388/.0693/.1275/.2164.
Single specialists (B) are all much worse than A (AUROC 0.51–0.65 vs 0.68–0.74); weather alone is near chance at long horizons.
**Reading:** with full information, no agent architecture beats the centralised model. D ≈ E ≈ A; D is ahead of plain late fusion only by 0.0001–0.0004.
Follow-up budget: validation log loss improved monotonically with budget; selected b*=6 (consult every specialist in depth) at every horizon, i.e. the bounded
budget never paid for itself on accuracy (b=0 is clearly worse: e.g. H=60 AUPRC .147 vs .188). Coordinator function ablations (no corroboration / contradiction /
staleness / missing) change log loss by ≤0.0002 – none matters materially; removing follow-up (=b0) is the only ablation with a visible cost.

## E7 availability (specialists down per network, persistent; q = 0,.1,.25,.5; 3 availability seeds) — `e7_e12_robustness.py`, `e7_paired.py`
Paired network-bootstrap (seed-0 pattern; `results/statistical_analysis/e7_paired.csv`; negative = first better; no multiple-comparison correction applied here):
* D vs A (clean-trained centralised): significantly better at every H for q=.25 and .5 (e.g. q=.5, H=60: −0.0055 [−0.0074,−0.0039]).
* **A_aug (centralised model trained with the same dropout augmentation) closes the gap**: D − A_aug ≈ 0 (q=.25 all H CIs include 0; q=.5: −0.0004 at H=30, −0.0005 at H=60 with CIs barely excluding 0).
* D vs D_clean_trained: availability-aware training matters (q=.5, H=60: −0.0085). E (single agent, clean-trained) degrades like A.
* D vs C3 (no coordination features): small, mostly significant gains (−0.0002…−0.0005).
**Reading:** the robustness comes from *training for failures*, not from the agent decomposition; coordination features add a small extra.

## E8 noisy / delayed / dropped signals — `results/robustness/e8_perturbation.csv`
Dropping records, delaying observations and their combination degrade all architectures almost equally (A ≈ D ≈ E to 4 decimals). The decoy injection (10%/30% of leading
alerts copied to wrong nodes) had **no measurable effect** (contradiction-flag rate 6.8% → 7.4%): that perturbation was too weak to test contradiction handling; a stronger one is needed before any claim.
