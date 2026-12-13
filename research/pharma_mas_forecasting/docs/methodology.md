# Methodology summary
1. Audit and reuse map: RESEARCH_AUDIT.md. 2. Dataset verification and leakage controls: DATA_LEAKAGE_AUDIT.md.
3. Architectures: docs/architecture.md. 4. Protocol, statistics and acceptance criteria: docs/experimental_protocol.md.
Training protocol: specialists and the single agent are fitted with 3-fold network-grouped cross-fitting on `train` (biweekly rows);
meta-models are fitted on the out-of-fold findings (with persistent per-network availability augmentation q∈{0,.2,.4} so that the
Coordinator learns to handle failed specialists; `D_clean_trained` is the un-augmented control); validation is used only to
choose the follow-up budget, fit Platt calibration (kept only if it beats raw by >0.5% in 2-fold network CV) and fix alert
thresholds (top 5% of validation scores). Test, OOD splits and the holdout never influence any fitted quantity.
