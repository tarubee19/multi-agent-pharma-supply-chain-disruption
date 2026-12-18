# Plan B — OOD information-degradation evaluation: results

Inference-only. Frozen models (seeds 2–5), frozen design (`OOD_EXPERIMENT_DESIGN.md`, committed before any OOD score). New evaluation split `planb_ood` (400 networks, 186,336 rows after the lag filter). Same rows, labels and degradation realisations for every model. Lower log loss is better. Differences are *first minus second*, so **negative = first model better**. Full tables: `results/ood_tables.md`; contrasts: `results/ood_contrasts_*.csv`; flags: `results/ood_flags.csv`; raw scores: `results/ood_scores_seed{2..5}.joblib`.

Margins: δ_retro = 0.00173 (derived retrospectively from Plan A G1 — **not preregistered, not G2-native**); δ_G2 = 0.0057 (mean of G2 per-horizon margins). Both reported; conclusions that depend on the choice are flagged.

## 1. Main comparison (mean log loss over seeds 2–5, headline severity)

| scenario | clean team | S-random team | S-fixed team | A_S_aug | E_S_aug |
|---|---|---|---|---|---|
| clean input | 0.16506 | 0.16531 | 0.16558 | 0.16489 | 0.16470 |
| **A. correlated group failure** (corr_q40) | 0.17792 | 0.17206 | 0.17356 | 0.17109 | 0.17098 |
| **B. stale** (50% units, 28 days) | 0.17253 | 0.17258 | 0.17262 | 0.17199 | 0.17182 |
| **C1. optimistic bias** (b=.30) | 0.16790 | 0.16818 | 0.16838 | 0.16776 | 0.16770 |
| **C2. noise** (k=.50) | 0.16586 | 0.16607 | 0.16628 | 0.16628 | 0.16580 |

Between-seed SD is ≤0.0013 everywhere (≤0.0006 for all masked models at headline).

## 2. Primary family (Holm over 20), log-loss differences [95% CI], per-seed signs

| mechanism | contrast | diff [CI] | seeds same sign | class (δ_retro) | class (δ_G2) |
|---|---|---|---|---|---|
| corr_q40 | S-random − clean | −0.00586 [−0.00705, −0.00483] | 4/4 | **SUPERIOR** | inconclusive (benefit exceeds δ_retro, not δ_G2) |
| corr_q40 | S-random − A_S_aug | +0.00097 [+0.00069, +0.00125] | 4/4 (centralised better) | equivalent | equivalent |
| corr_q40 | S-random − E_S_aug | +0.00108 [+0.00078, +0.00139] | 4/4 (centralised better) | equivalent | equivalent |
| corr_q40 | A_S_aug − A_aug | −0.00073 [−0.00094, −0.00053] | 4/4 | equivalent | equivalent |
| corr_q40 | E_S_aug − E_aug | −0.00072 [−0.00091, −0.00053] | 4/4 | equivalent | equivalent |
| stale_p50_L28 | S-random − clean | +0.00005 [−0.00007, +0.00016] | 3/4 | equivalent | equivalent |
| stale_p50_L28 | S-random − A_S_aug / E_S_aug | +0.00058 / +0.00076 | 4/4 each | equivalent | equivalent |
| bias_b30 | S-random − clean | +0.00029 [+0.00009, +0.00048] | 4/4 (masked worse) | equivalent | equivalent |
| bias_b30 | S-random − A_S_aug / E_S_aug | +0.00043 / +0.00049 | 4/4 each | equivalent | equivalent |
| noise_k50 | S-random − clean | +0.00021 [+0.00011, +0.00030] | 4/4 (masked worse) | equivalent | equivalent |
| noise_k50 | S-random − A_S_aug / E_S_aug | −0.00021 / +0.00027 | mixed / 4/4 | equivalent | equivalent |
| stale/bias/noise | A_S_aug−A_aug, E_S_aug−E_aug | |diff| ≤ 0.00023 | | equivalent | equivalent |

("equivalent" = Holm-significant equivalence within ±δ, including "detectable but negligible" cases where the CI excludes 0 but lies inside ±δ.)

Secondary (Holm over 50; the design text said 55 — 10 non-headline scenarios × 5 contrasts = 50 is the correct count): S-random − clean for corr_q20 = −0.00263 and corr_q60 = −0.00966, both 4/4 seeds and SUPERIOR under δ_retro; **q60 is also beyond δ_G2**. For every stale/bias/noise severity the S-random − clean difference lies within ±0.0003 (equivalent). Detail by severity is in the CSVs.

## 3. Mechanism-level hypothesis outcome

Flags are mechanical (`ood_flags.csv`).

| mechanism | team masking helps beyond clean (A) | team beats both matched centralised (multi-agent advantage) | centralised masking helps | verdict |
|---|---|---|---|---|
| A. correlated failure | **Yes under δ_retro; under δ_G2 only at q60** | **No** (centralised nominally better, 4/4 seeds, within δ) | No beyond δ (but −0.0007 nominal, 4/4) | A-and-C under δ_retro; B/inconclusive at headline under δ_G2 |
| B. stale | No | No | No | **D** |
| C1. bias | No (masked slightly worse, negligible) | No | No | **D** |
| C2. noise | No (masked slightly worse, negligible) | No | No | **D** |

## 4. Other metrics

* **AUROC (H30)**, correlated failure q40: clean team .6127, S-random .6454, A_S_aug .6509, E_S_aug .6521 — masking preserves ~0.03–0.04 AUROC, centralised slightly more. Stale/bias/noise: all models within ≈0.005 AUROC of each other.
* **Brier**: same ordering, differences ≤0.0008 at q40, ≤0.0003 elsewhere.
* **Calibration (H30)**: under correlated failure the clean team is miscalibrated (slope .84, ECE .018 at q40) while masked models stay near calibrated (S-random slope 1.03, ECE .005; A_S_aug ECE .002). Stale snapshots shift all models equally toward over-prediction (intercept −0.13 at p50/L28, −0.52 at p75; slope .92→.78) and optimistic bias drives under-prediction (intercept +0.55 at b30) for **every** family — masking does not protect calibration for value-based degradation.
* **S-fixed** is between clean and S-random under correlated failure (0.17356) and indistinguishable from clean elsewhere.

## 5. Interpretation

* **Supported:** training-time unit masking transfers to a *different missingness pattern* (correlated feature-group failure, with more hidden units than the training masks for several specialists, 4/4 seeds, increasing with severity). The size of the benefit (0.006 at q40, 0.010 at q60 of log loss) exceeds δ_retro at all three severities; it exceeds δ_G2 only at q60. Whether it is "practically important" therefore depends on the margin, which neither is native to this study.
* **Not supported:** any benefit for value-based degradation (stale snapshots, optimistic bias, noise). Masked and unmasked models behave the same (differences ≤0.0003, tiny harm for masked under bias/noise). Masking teaches robustness to *absence*, not to *wrong or old values*.
* **No multi-agent advantage:** matched centralised models (A_S_aug, E_S_aug) are equal or slightly better than the S-random individual team in every mechanism and in every seed for correlated failure/stale/bias; none is beyond δ. Equivalence, not superiority, is the finding.
* Caveat on mechanism A: it is OOD in correlation structure and extent but it is still *missingness* (NaN), the same channel masking trains. It is the least "unseen" of the mechanisms; the absence of effects in B/C is the more informative negative.

## 6. Deviations and additions from the frozen design (none affect scoring)

* Holm count for the secondary family is 50, not 55 (arithmetic error in design text; contrasts themselves unchanged).
* `A_aug`/`E_aug` supporting models and a bit-exact repro check of the scoring path (`results/repro_check_seed2.json`) were added before scoring.
* The evaluation parquet was committed to git (60 MB; no history rewrite).
* While scoring ran I saw seed-5 per-scenario mean losses in the run log; the analysis and rules were already frozen and nothing was changed.
* No seed was missing; no run failed; no model, config or split was modified. `artifact_manifest.py verify`: ALL UNCHANGED (299 files).

## 7. Reproduction

```bash
cd research/pharma_mas_forecasting/PLAN_B/ood_experiment
python gen_ood_split.py            # 9 s
python audit_artifacts.py && python describe_scenarios.py && python artifact_manifest.py write   # pre-scoring
MODE=repro SEEDS=2 python run_ood.py   # optional bit-exact check, ~3 min
nohup bash run_all.sh 2 3 4 5 &         # ~3 h, serial (never run two LightGBM jobs at once)
python -W ignore ood_analysis.py        # B=4000, ~20 s
python artifact_manifest.py verify
python -m pytest -q tests ../tests
```
