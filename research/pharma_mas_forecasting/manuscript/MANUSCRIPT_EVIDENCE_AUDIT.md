# Manuscript evidence audit (internal)

Purpose: trace every quantitative statement in `main_manuscript.tex` to a stored artifact. No model was trained and no original Plan A / Plan B result was modified.

## 1. Experiment inventory

| Phase | Data | Seeds | Status in paper | Source |
|---|---|---|---|---|
| Plan A on G1 (PharmaNet-Disrupt v2) | train 2000 / val 400 / test 400; test split reused during development | – | Exploratory; only used to set the *retrospective* margin (0.0017344) | `results/final/consolidated_results.csv`, `margin.json` |
| Plan A G2 confirm (pre-registered) | `confirm`, 400 networks | 3 | Described as first phase (failure-aware training, not decomposition, explains robustness; D vs A_aug/E_aug 30/32 equivalent) | `results/final/g2_confirm_*.csv`, `docs/PREREGISTRATION_G2_CONFIRM.md` |
| Plan B pilot | `planb_pilot`, 400 networks (3868 nodes) | 0, 1 | Exploratory; level selection used the **validation** split only | `PLAN_B/PILOT_RESULTS.md`, `SELECTION_REPORT.md` |
| Plan B confirmation | `planb_confirm`, seed 20260707, 400 networks (3745 nodes, 194,740 rows) | 2–5 | Confirmatory; protocol hash begins 2e8ab241 (verified before opening) | `PLAN_B/results/confirmation/*`, `CONFIRMATION_PROTOCOL.md` |
| Plan B OOD | `planb_ood`, seed 20260808, 400 networks (3882 nodes, 201,864 rows) | 2–5 (inference only) | Confirmatory-style but inference-only; no re-selection | `PLAN_B/ood_experiment/results/*` |

Arms in the paper: clean team (= Plan A D), S-fixed / S-random (individual and common levels), Arm M, A, E, A_aug, E_aug, A_S_aug, E_S_aug (matched).
Selected levels (validation only): S-fixed hides 1/6/4/2/3 units (logistics/operations/regulatory/financial/network), weather clean; S-random R1 (logistics, financial, network), R2 (operations, regulatory).

## 2. Architectures implemented vs not
Implemented and evaluated: A, A_aug, B (independent specialists), C1/C2/C3 fusion, D (coordinator + GBM), E/E_aug, GRU variants (Plan A, negligible/inconclusive), Arm M. F is an alias of C3 (not an LLM).
**Not implemented**: sequential or parallel agent-coordination schemes (the "sequential" module is a GRU temporal model) and the LLM coordinator (E6, never run). The paper states this under Limitations and does not claim these were tested.

## 3. Verification
- `scripts/verify_numbers.py` recomputes group means from raw per-network arrays and compares with stored tables: 145 PASS.
- `scripts/make_tables.py` recomputes the bootstrap (B=4000, rng 12345, two-way seeds×networks) and matches stored `confirmation_contrasts.csv` to ~1e-16 with identical classes.
- planb_confirm sha256 prefix 2e8ab241 verified; planb_ood sha256 matches `planb_ood.sha256`.
- Split sizes recomputed from generator outputs (table 2 of the paper).

## 4. Points where wording matters
1. **Retrospective margin.** δ_retro = 0.0017344 is the mean of Plan A G1 margins, applied retrospectively to G2; it is not G2-native or pre-registered. δ_G2 = 0.0057188 is computed from G2. Both reported everywhere.
2. **Confirmation, S-random vs clean over all 10 scenarios** (−0.00230): stored analysis says superior (δ_retro); recomputed Holm family labels it equivalent at δ_G2. The paper reports the dependence on margin and treats the within-feed result (superior under both) as the substantive claim.
3. **OOD correlated failure q=0.4** (S-random − clean −0.00586 [−0.00705,−0.00483]): superior under δ_retro, inconclusive under δ_G2; q=0.6 superior under both.
4. **Within-feed degradation is in-family** (the training masks are of the same type), so it is not a transfer test.
5. **Matched centralised comparison:** all four primary contrasts equivalent (+0.00054…+0.00128, 4/4 seeds), centralised nominally better. Paper reports equivalence, not superiority.
6. Pilot used 2 seeds; pilot clean-input costs (+0.00056 / +0.00019) are not used as evidence.
7. Training-max coverage shares (corr_q40: weather .358, logistics .150, operations .060, regulatory .415, financial .182, network 0) are used only to motivate a labelled hypothesis.

## 5. Untested but potentially valuable comparisons (NOT run)
- Fresh OOD data-generating seeds / second generator to test robustness of the correlated-failure finding.
- Missing-count indicators or explicit mask inputs to specialists (decision PB3 omitted them).
- Coordinator trained on masked out-of-fold outputs.
- Correlated-failure groups used *in training* (to test whether transfer limits are due to coverage).
- Sequential/parallel agent protocols and an LLM coordinator.
- Real-world (non-synthetic) supply-chain feeds.
- Transient (time-varying) outages and label-dependent missingness.
