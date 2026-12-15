# Continuation status (recovered at the start of Plan A closure)

**Repository state.** Branch `claude/exciting-cannon-vxx4hb`, clean working tree, latest commit `f30456b` ("Fault-localisation follow-up ..."). All work lives in `research/pharma_mas_forecasting/` (PKG); the public `main` branch does not contain it. Historical results were preserved; nothing was overwritten.

**Last completed experiment.** Fault-localisation follow-up (native diagnostics for A_aug/E_aug, D ablation, per-feed recall, confusion matrices, latency): `results/final/faultloc2_*`, manuscript §5.9b.

**Completed (verified present on disk with scripts, raw per-network results and consolidated tables).**
| Experiment | Evidence on disk |
|---|---|
| G1 5-seed matched comparison, availability 100/75/50/25%, H7-60 | `results/multiseed/`, `results/final/paired_contrasts.csv`, `consolidated_results.csv` |
| Equivalence margin (G1 validation) and TOST audit | `results/final/margin.json`, `equivalence_audit*.csv`, `docs/EQUIVALENCE_AUDIT.md` |
| G2 frozen transfer / retrain (3 seeds) / fresh confirm split (pre-registered) | `results/g2_*`, `docs/PREREGISTRATION_G2_CONFIRM.md` |
| GRU original (1 seed, confounded) and fair-budget (3 seeds) | `results/gru`, `results/grufair`, fit logs |
| Silent-corruption replication (5 seeds x 2 draws), provenance/faithfulness (P1-P4b) | `results/corruption`, `results/final/p*_5seeds.csv` |
| Fault localisation v1 and v2 (3 seeds, 3 mechanisms) | `results/faultloc`, `results/final/faultloc*` |
| Early-warning evaluation E12 (G1, seed 0, **clean** models A, D, E, C3, C1; H30/H60 only) | `results/early_warning/e12_test.csv`, `e12_holdout.csv` |
| Final holdout (evaluated once, Phase 1) | `results/early_warning/e12_holdout.csv`, final_holdout script |

**Incomplete / not run.** E6 (LLM coordinator) and E13 (hospital simulation): deliberately deferred. Literature verification: blocked (hosts unreachable), see `docs/LITERATURE_VERIFICATION_STATUS.md`.

**Gaps found in this audit.**
1. **Coordinator-evidence-into-centralised-model experiment does not exist.** D's meta-model sees only coordinator features (specialist logits, corroboration, contradictions, staleness, missingness, follow-up) and no raw features; A_aug sees only raw features; E uses its own all-feature agent outputs. Nothing trains a centralised model on raw features **plus** the coordinator's aggregated specialist evidence, so "does coordinator evidence add information beyond the raw features?" is untested (D ablations only drop functions from D itself).
2. Early-warning (E12) exists only for clean-trained models, one seed, H30/H60; no failure-aware models, no per-type/severity breakdown, no H7/H14.

**Exact next steps.** (1) Pre-register and run the coordinator-evidence experiment (G1 5 seeds + G2 3 seeds with a fresh untouched G2 split `confirm2`, generated before scoring); (2) extend early-warning event metrics to failure-aware models under the same frozen bundles if cheap; (3) statistical/reproducibility audit; (4) literature file (primary sources still unreadable); (5) manuscript, final conclusion, STOP.

## Update (stopped at user request)
Completed: coordinator-evidence experiment on G1 (5 seeds; `results/ac/`, `results/final/ac_G1_test_*.csv`): 32/32 primary cells equivalent for AC_full vs A_aug and vs D, 0 Holm-significant, max |diff| 0.0006 log loss (development evidence: reused G1 test split).
Not run (stopped; no process was running when the stop was received, the G2 stage and early-warning extension had produced no output): G2 coordinator-evidence on `confirm2` (split generated, never scored, still untouched), `e12b_failure_aware.py` early-warning extension, final audit/manuscript documents of the plan_a_closure folder (only CONTINUATION_STATUS.md and LITERATURE_AND_NOVELTY.md written). To resume: `bash` the G2 portion of the queue script (train_ac with GEN=g2 PRE=g2_, eval_ac on test and confirm2, comparators on confirm2), then `e12b_failure_aware.py`.
