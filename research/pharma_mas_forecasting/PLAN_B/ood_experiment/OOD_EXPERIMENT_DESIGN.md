# Plan B — Inference-only OOD information-degradation experiment: FROZEN DESIGN

Status: frozen and committed **before any OOD model score was produced.** The only model-touching step run earlier is a code-path reproduction (`MODE=repro`) that re-scores the already-analysed confirmation `avail100` scenario for seed 2 and matched the stored losses to 0.0 for all 7 models (`results/repro_check_seed2.json`). It informs nothing about OOD behaviour.

## 1. Research question and hypotheses
Plan B showed that masking-trained specialists beat the clean team under within-feed degradation drawn from the *same family* as the training masks, while matched centralised models (`A_S_aug`, `E_S_aug`) were equal or slightly better (outcome B).
**Question:** does training-time missingness augmentation improve robustness when information degrades in ways that differ from the training masks?
For each of four OOD mechanisms (correlated group failure, stale information, systematic bias, measurement noise) at a pre-declared *headline* severity:
* **H1 (team masking generalises):** `random_individual` − `clean` has 95% CI upper bound < −δ.
* **H2 (matched centralised models benefit at least as much):** `A_S_aug` and `E_S_aug` are not beaten by `random_individual` beyond δ.
* **H3 (multi-agent advantage):** `random_individual` beats both `A_S_aug` and `E_S_aug` beyond δ (Holm-significant).
Interpretation labels A/B/C/D are defined mechanically in §8. Nothing here is tuned; negative findings are reported as such.

## 2. Frozen models (no retraining, recalibration, tuning or selection)
Seeds **2, 3, 4, 5** (the four confirmation seeds); all four checkpoints sets load and verify (`ARTIFACT_AUDIT.md`, `results/audit.json`). Models per seed, all from existing caches in `data/cache/`:
`clean` (Plan A D team = `clean` entry of `planb_g2_confirm_teams_seed{s}`), `random_individual` (S-random, frozen selection weather clean / logistics R1 / operations R2 / regulatory R2 / financial R1 / network R1), `fixed_individual` (S-fixed, secondary: clean / nh1 / nh6 / nh4 / nh2 / nh3), `A_S_aug`, `E_S_aug` (`planb_g2_central_s_seed{s}`), and supporting `A_aug`, `E_aug` (Plan A augmented centralised models without unit masking; needed for the differential-benefit contrasts). Raw (uncalibrated) probabilities throughout. The meta-models and coordinator budgets are exactly those used in the confirmation. Availability matrix = all ones: information degrades *inside* feeds and no feed is flagged unavailable.

## 3. Evaluation population
New G2 split **`planb_ood`**: 400 networks, `gen2.generate(400, seed=20260808)` (existing validated generator, never-used seed; no scenario-id overlap with train/val/test/confirm/confirm2/planb_pilot/planb_confirm, verified). File hashes in `data/planb_ood.sha256` (the parquet, 60 MB, was committed in the freeze commit because the repo ignore rule did not cover this folder; it is also regenerable deterministically with `gen_ood_split.py`). Rows are sampled every 14 days per node (52 rows per node). **Evaluation rows**: those with within-node position ≥ 4 (t ≥ 62), 186,336 of 201,864 rows, identical for every scenario and model, so that every stale lag (1/2/4 rows) has a real earlier snapshot; the clean evaluation uses the same rows (paired). Labels y7/y14/y30/y60 with −1 = masked, unchanged.
Not used: `confirm2`, G1 test, `holdout_iid`, or any train/val/pilot/confirmation rows for scoring.

## 4. Degradation mechanisms (defined from the schema and generator before scoring)
Features are trailing as-of summaries of 11 latent-driven signals and alert/network feeds; the 150 columns split into 31 *dynamic units* (prefix before `__`) plus static columns (`tier`, `region`, `net_*`; never altered). Missing = NaN (never 0); no missing-count indicators are added.

**A. Correlated feature-group failure (`corr_q20/40/60`).** Five disjoint groups tied to the generator's data sources / latent drivers (they cross specialist boundaries):
`quality_measurement` {batch_reject_rate, deviations, open_investigations, release_delay_days} (driven by quality factor), `delivery_performance` {otif_rate, fulfil_cv, responsiveness_days, utilisation, lead_time_dev_days} (logistics/execution factors), `finance_signals` {credit_risk_score, payment_terms_stress_days} (financial factor), `external_regional` {ext_storm, ext_port, ext_trade_risk, al_region_eventrep, al_region_vague} (region-group-level feeds), `alert_pipeline` (all remaining `al_*` units: the shared alert/news pipeline). Each network's groups fail **jointly** with probability q ∈ {0.2, 0.4, 0.6} (persistent for the whole network; if all five would fail one random group is kept). Headline: q = 0.4.
*OOD-ness (computed model-free, `results/scenario_descriptors.csv`):* the training masks hid ≤ n_hide(0.75) units of a specialist, independently per specialist. Correlated failure hides cross-specialist sets and, at q = 0.4, exceeds the training maximum for 36% (weather), 15% (logistics), 6% (operations), 42% (regulatory), 18% (financial) of networks; so it is OOD in joint structure and, partly, in depth.

**B. Stale information (`stale_p{25,50,75}_L28`, `stale_p50_L14`, `stale_p50_L56`).** The table has regular 14-day rows per node and every feature is a trailing as-of statistic, so a stale feed is implemented as a *complete earlier snapshot*: for a stale unit all its columns equal the value the same node's feed showed `lag` rows (14·lag days) earlier. Per network a fraction p of the 31 dynamic units is stale (exact count floor(p·31+0.5), persistent). Static columns, labels, t and ids are never shifted; the source row is always strictly earlier in the same node (asserted). Raw hourly history is not available, so only whole-snapshot staleness at 14-day granularity is supported (limitation). Headline: p = 0.5, lag 28 days (2 rows); sensitivity: p = 0.25/0.75 at 28 days, lags 14 and 56 days at p = 0.5.

**C. Value corruption.** Two mechanisms evaluated separately, both primary:
*C1 systematic bias (`bias_b15/30/50`):* optimistic under-reporting with gain 1−b on 10 signals with an unambiguous health direction (otif_rate, lead_time_dev_days, fulfil_cv, responsiveness_days, batch_reject_rate, deviations, open_investigations, release_delay_days, credit_risk_score, payment_terms_stress_days): level statistics (last, mean30, mean90) → (1−b)·x (otif_rate → 1−(1−b)(1−x), staying in [0,1]); d30 and trend scale by (1−b); z, age, n90, never are invariant under an affine map and unchanged, so all derived statistics stay mutually consistent. Utilisation (non-monotone health meaning) is excluded. Headline b = 0.30.
*C2 measurement noise (`noise_k25/50/100`):* the latest reading of 8 continuous signals (counts excluded) gets additive Gaussian noise k·σ_s, σ_s = std of `<signal>__last` over the **train** split (`noise_scales.json`, computed before scoring), clipped to the generator's physical ranges; d30 shifts by the realised change in `last`; aggregates (mean30/90), z, trend are not recomputed (documented approximation). Headline k = 0.5.
Severities were fixed by convention (ladders 0.2/0.4/0.6, 0.15/0.3/0.5, 0.25/0.5/1.0×σ, 25/50/75% units), not from model performance.

## 5. Realisations
A scenario table depends only on (scenario, model seed): every model family of a seed scores the identical degraded table (asserted equal on protected columns; tests cover repeatability). Different seeds get different realisations (seed-specific RNG streams 31000/32000/33000/34000 + 100·seed + name hash).

## 6. Metrics
Primary: **log loss** (mean over horizons 7/14/30/60), per seed and pooled. Secondary: AUROC (7/14/30/60), ECE (10 bins), Brier score, and logistic-recalibration slope and intercept at H30 (diagnostics only; probabilities are never recalibrated).

## 7. Statistical analysis (`ood_analysis.py`, frozen)
Paired contrasts on identical rows. Two-way bootstrap (4000 replicates, resampling the 4 seeds and the 400 networks, same resample for all models), percentile 95% CI, p_sup = P*(d ≥ −δ), p_inf = P*(d ≤ δ), p_eq = max(P*(d ≥ δ), P*(d ≤ −δ)) (+1/(B+1) smoothing), Holm within family. Classes: SUPERIOR / equivalent (within ±δ) / INFERIOR / inconclusive; "detectable but negligible" = CI excludes 0 but lies inside ±δ. **Equivalence is claimed only when the equivalence test is Holm-significant, never from a non-significant difference.** With 4 seeds the seed-resampling is coarse; per-seed differences and sign counts are always reported.
* **Primary family (Holm over 20):** per mechanism at the headline severity: P1 `random_individual`−`clean`, P2 `random_individual`−`A_S_aug`, P3 `random_individual`−`E_S_aug`, P4 `A_S_aug`−`A_aug`, P5 `E_S_aug`−`E_aug` (P4/P5 = benefit of unit-masking augmentation for centralised models).
* **Secondary:** same five contrasts at the other severities (Holm over 55); reference clean input (Holm over 5); S-fixed contrasts (Holm over 20); Brier contrasts (descriptive); AUROC/ECE/calibration tables.
* **Margins.** δ = 0.00173 = mean of Plan A's G1-derived per-horizon margins (`results/final/margin.json`) and was **derived retrospectively from Plan A G1 results, not independently pre-registered and not G2-native**; a G2-derived δ = 0.0057 (mean of the per-horizon G2 values 0.0013/0.0025/0.0057/0.0135) is run as a full sensitivity analysis. Both are conventions for "practically negligible", not demonstrated clinical or operational thresholds; classes that change between them are flagged as margin-dependent.

## 8. Interpretation rules (mechanical, per mechanism, headline severity)
A = P1 CI upper < −δ (team masking helps OOD). B = not A (benefit not shown beyond the training-like case). C = neither P2 nor P3 is SUPERIOR (matched centralised not beaten). D = not A and neither P4 nor P5 shows a benefit beyond δ (no model class generalises). Multi-agent advantage = P2 and P3 both SUPERIOR. Reported separately for each mechanism with δ_retro and δ_G2.

## 9. Exclusions and limitations (summary; `OOD_LIMITATIONS.md`)
Synthetic G2 only; no real pharmaceutical data; transforms are feature-level approximations (no raw-reading history); masks/stale/noise are my own constructed families, not shown to match real failure modes; meta-model trained on clean specialist outputs; 4 seeds; two retrospective/convention margins; the clean evaluation rows exclude the first 4 sampled rows per node.

## 10. Runtime and commands
≈ 2.8 min per scenario per seed (15 scenarios incl. clean) ≈ 42 min per seed ≈ 3 h total on 4 cores; serial.
```
python research/pharma_mas_forecasting/PLAN_B/ood_experiment/gen_ood_split.py
python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/audit_artifacts.py
python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/describe_scenarios.py
python research/pharma_mas_forecasting/PLAN_B/ood_experiment/artifact_manifest.py write
MODE=repro SEEDS=2 python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/run_ood.py
for s in 2 3 4 5; do SEEDS=$s python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/run_ood.py; done
python -W ignore research/pharma_mas_forecasting/PLAN_B/ood_experiment/ood_analysis.py
python research/pharma_mas_forecasting/PLAN_B/ood_experiment/artifact_manifest.py verify
python -m pytest -q research/pharma_mas_forecasting/PLAN_B/ood_experiment/tests research/pharma_mas_forecasting/PLAN_B/tests
```
## 11. Deviations from the request
None at freeze time. (Added beyond the request: supporting models `A_aug`/`E_aug`, and the reproduction check.)
