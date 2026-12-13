# Data leakage audit
Evidence: `data/reports/dataset_verification.json` (script `experiments/baselines/verify_dataset.py`), `tests/test_core.py`.
| Check | Result |
|---|---|
| Documented vs actual counts (3,600 + 400 holdout) | match |
| Content hashes vs `MANIFEST_v2_content.json` | 257/257 files match, 0 mismatches |
| Network overlap across splits (v1 seeds) | none, including `holdout_iid` |
| Timestamp ordering | observation ≥ ingestion ≥ publication for all alerts/signals; forecast records have event_time > observation_time by design (11.5% of alerts) and are only usable once observed |
| Future records | deleting every record observed after day 300 leaves features at t≤300 identical (max diff 0.0, 2,022 rows, 8 networks) |
| Hidden columns (`true_*`, `label_*`, `v2_pathway`, `decision_day`) in features | none |
| Forbidden features (t, node_id, scenario_id, days_to_onset, y*) | none |
| Entity leakage | node ids repeat across networks (e.g. MFR-IN-00) but are not features; all features are within-network |
| Preprocessing leakage | learners fitted on train only; tier/region encodings fixed; no scaler fitted on evaluation data (LR/RF imputers inside the learner) |
| Stacking leakage | meta-models use 3-fold network-grouped out-of-fold findings; validation never trains base/meta models (only budget selection, calibration, thresholds) |
| Specialist information asymmetry | specialists see disjoint column sets; partition of the 150 columns is complete and disjoint (tested) |
| Equal information across architectures | all architectures consume the same 150 columns; A_aug/E/D differ only in how they are trained/organised |
| Holdout | fresh seeds; evaluated once after freezing; the OOD splits and `test` were used in earlier phases for other models and are NOT untouched |
Remaining risks: (i) A_aug/D use availability-augmentation q∈{0,.2,.4} while the test pattern uses a different persistent-per-network scheme with q up to .5 (a deliberate extrapolation);
(ii) `net_headroom` is partially linked to a hidden factor (documented in Phase 3); (iii) hyper-parameters of LightGBM were fixed a priori, not tuned, for all architectures.
