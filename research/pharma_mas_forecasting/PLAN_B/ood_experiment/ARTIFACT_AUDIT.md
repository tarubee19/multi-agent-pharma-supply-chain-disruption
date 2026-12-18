# Artifact and data audit (Phase 1)

Produced by `audit_artifacts.py` (machine-readable: `results/audit.json`) before any OOD scoring. A checkpoint was accepted only if it **loaded**, contained the expected components and the frozen Plan B selections, and (for seed 2) reproduced the stored confirmation score exactly.

## 1. Checkpoints and seeds (all four confirmation seeds usable; none missing, none substituted)

| seed | clean bundle (Plan A D + A_aug) | E_aug | masked candidates | A_S_aug/E_S_aug | fitted team meta | loads | frozen selections present |
|---|---|---|---|---|---|---|---|
| 2 | `data/cache/g2_arch_bundle_seed2.joblib` (304.0 MB, 4fe2a610894dd4f1) | `data/cache/g2_e_aug_seed2.joblib` (98f557091d6def3f) | `data/cache/planb_g2_cands_seed2.joblib` (17 candidates, acdb2b13e64e0bde) | `data/cache/planb_g2_central_s_seed2.joblib` (23efc4d8a12fa4de) | `data/cache/planb_g2_confirm_teams_seed2.joblib` teams clean, fixed_common_f50, fixed_individual, random_common_R2, random_individual (a8883dbb1e4ba125) | True | True |
| 3 | `data/cache/g2_arch_bundle_seed3.joblib` (303.9 MB, 5db1620d2102af8b) | `data/cache/g2_e_aug_seed3.joblib` (ee498aacbae3f830) | `data/cache/planb_g2_cands_seed3.joblib` (17 candidates, c77efd791858cd8d) | `data/cache/planb_g2_central_s_seed3.joblib` (e50e4aa791d9f20b) | `data/cache/planb_g2_confirm_teams_seed3.joblib` teams clean, fixed_common_f50, fixed_individual, random_common_R2, random_individual (709fb05ae2044e73) | True | True |
| 4 | `data/cache/g2_arch_bundle_seed4.joblib` (303.9 MB, 6cbe1cabed8c590b) | `data/cache/g2_e_aug_seed4.joblib` (1f8b6334f455a758) | `data/cache/planb_g2_cands_seed4.joblib` (17 candidates, 2880707ee730c7ce) | `data/cache/planb_g2_central_s_seed4.joblib` (6698bfef0da970a8) | `data/cache/planb_g2_confirm_teams_seed4.joblib` teams clean, fixed_common_f50, fixed_individual, random_common_R2, random_individual (47091b9e29d8e97a) | True | True |
| 5 | `data/cache/g2_arch_bundle_seed5.joblib` (303.8 MB, f87651f4a080a6f2) | `data/cache/g2_e_aug_seed5.joblib` (4141f95713aa5836) | `data/cache/planb_g2_cands_seed5.joblib` (17 candidates, 2894f695c46cfe8f) | `data/cache/planb_g2_central_s_seed5.joblib` (3ed8e47b9ad7068f) | `data/cache/planb_g2_confirm_teams_seed5.joblib` teams clean, fixed_common_f50, fixed_individual, random_common_R2, random_individual (8cb2883966d7e991) | True | True |

Model identities: `clean` = Plan A D team (clean-trained specialists, failure-aware meta) = `clean` entry of the confirmation team file; `random_individual` / `fixed_individual` = frozen S-random / S-fixed team selections (selection.json: random = weather clean, logistics rand_R1, operations rand_R2, regulatory rand_R2, financial rand_R1, network rand_R1; fixed = clean, fixed_nh1, fixed_nh6, fixed_nh4, fixed_nh2, fixed_nh3) with their confirmation-fitted meta-models/thresholds/budgets; `A_S_aug`, `E_S_aug` = Plan B matched centralised models trained on 6 stacked masked copies of the train rows; `A_aug`, `E_aug` = Plan A augmented centralised models (no unit masking). Seed 2 uses Plan A's deterministic G2 bundles; seeds 3-5 were trained by the unchanged Plan A scripts during the confirmation.

**Code-path verification:** `MODE=repro` re-scored the (already-analysed) confirmation `avail100` scenario for seed 2 with the OOD pipeline: all seven models matched the stored confirmation losses with absolute difference 0.0 (`results/repro_check_seed2.json`). This confirms the loaded checkpoints are the intended ones and that preprocessing/inference are identical to the confirmation.

## 2. Data split identities

* G2 generator `src/generator2/gen2.py` (precursor-scheduled events; as-of trailing windows; labels y_H = new onset in (t, t+H], −1 masked). Splits already used: train (1000 nets), val (200), test (400), confirm, confirm2, planb_pilot (seed 20260606), planb_confirm (seed 20260707).
* New split **planb_ood**: 400 networks, generator seed 20260808, 201864 rows, 400 networks, ids like `g2-20260808-00000`; scenario-id overlap with every earlier split = [0] (verified per split); same 157 columns as `planb_confirm` (True); regular 14-day sampling (True), rows per node [52], t in [6, 720]; parquet sha256 prefix 9cac613f8de5b24a. Evaluation rows after the lag filter: 186336. Clean-table NaN share 0.136.

## 3. Feature schema and specialist mapping

150 feature columns; specialists (columns): {'weather': 6, 'logistics': 17, 'operations': 80, 'regulatory': 13, 'financial': 22, 'network': 12}. 31 dynamic signal units plus static columns (`tier`, `region`, `net_*`). Units = prefix before `__` (the same unit definition as the Plan B training masks). OOD groups (columns): {'quality_measurement': 36, 'delivery_performance': 45, 'finance_signals': 18, 'external_regional': 15, 'alert_pipeline': 26}; groups disjoint = True, cover every dynamic unit exactly = True.

Specialist units: weather {ext_storm(5), al_region_eventrep(1)}; logistics {lead_time_dev_days(9), ext_trade_risk(3), ext_port(5)}; operations {otif, fulfil_cv, responsiveness, utilisation, batch_reject, deviations, open_investigations, release_delay (9 each), al_qdev, al_planned, al_allocation, al_eventrep (2 each)}; regulatory {al_warning_letter, form483, capa, resolved, rumour (2 each), dups, res_conf, days_since_leading (1 each)}; financial {credit_risk_score(9), payment_terms_stress_days(9), al_distress(2), al_disc_notice(2)}; network {al_sources, al_region_vague, net_* (8), tier, region}.

## 4. Temporal semantics and preprocessing
* Every dynamic feature is a trailing as-of statistic computed at the row's day t from events up to t only (window features, last value, age, z, d30 = last − mean30, trend over 90 days). Hidden factors and event schedules are never in the table. Labels look forward from t.
* Rows are 14 days apart per node, so an earlier row of the same node is a genuine earlier as-of snapshot of the same feeds: the only temporal history the table supports. Raw per-day readings are NOT in the table.
* Missing values are NaN, handled natively by LightGBM; `tier`/`region` one-hots via `K.matrix`/`A.to_matrix`. No missing-count indicators exist or are added. Raw probabilities, clipped by `EM.clip`.

## 5. Is each proposed degradation scientifically implementable?
| mechanism | implementable? | how / limit |
|---|---|---|
| A correlated group failure | **Yes** | groups defined from the generator's data-source/latent-driver structure; NaN semantics identical to training masks; joint, cross-specialist structure and (for small specialists) depth beyond the training maximum make it OOD. |
| B stale information | **Yes, restricted** | whole-snapshot lag of 14/28/56 days using earlier rows of the same node; no sub-14-day staleness and no per-reading lag; age/derived statistics are those of the old snapshot (a feed that is unaware of its staleness). |
| C1 systematic bias | **Yes** | exact affine consistency across last/mean30/mean90/d30/trend/z for 10 monotone-health signals; utilisation excluded; physical range respected (otif stays in [0,1]). |
| C2 measurement noise | **Yes, approximate** | noise on the latest reading (and d30); mean30/mean90/z/trend not recomputed because raw readings are unavailable; counts and non-monotone signals excluded; scale = train SD. |

## 6. Limitations found in the audit
* Single synthetic lineage (G2); feature-level, not raw-reading-level, corruption.
* The first 4 sampled rows per node (t < 62) are excluded for every scenario so that all stale lags have a source row.
* The evaluation parquet was committed to git in the freeze commit (60 MB, above GitHub's recommended size) because the repo ignore rule did not cover the new folder.
* Confirmation-fitted team meta-models are used (trained on clean specialist outputs); nothing was refit.
* Existing-artifact integrity is enforced by `artifact_manifest.py` (299 files hashed before scoring; verified after scoring).
