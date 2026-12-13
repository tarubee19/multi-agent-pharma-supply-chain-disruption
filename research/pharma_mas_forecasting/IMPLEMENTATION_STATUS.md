# Implementation status
| Component | Status | Where |
|---|---|---|
| MAPSC adapter (no modification of mapsc) | done, tested | src/adapters |
| 6 learned specialist agents (basic/deep views, 3-fold OOF) | done | src/agents/specialist.py |
| Coordinator (corroboration, contradiction rules, staleness, missingness, bounded follow-up, failure masking, provenance `explain_row`) | done | src/coordination |
| Late fusion C1/C2/C3, GBM meta-model | done | src/fusion/meta.py |
| Architectures A, A_aug, B, C, D, E | done | src/architecture |
| F (LLM coordinator) | **not implemented/run** (no API access) | — |
| Baselines LR/RF/XGB/LGBM/GRU | done (XGB untuned) | src/forecasting |
| Calibration (Platt vs raw via CV) | done; raw kept everywhere | src/forecasting/calibrate.py |
| Hospital input adapters | design only | docs/deployment_design.md |
| E13 operational simulation | not run | — |
| Tests | 10 research tests pass; original suite: see MASTER_PROGRESS | tests/ |
Reproduce (from repo root): `python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 4`; `experiments/baselines/{gen_holdout,build_tables,verify_dataset,e1_centralised}.py`;
`experiments/architectures/{train_arch,e2_e5_evaluate,stats_compare,final_holdout}.py`; `experiments/robustness/{e7_e12_robustness,e7_paired,e8b_strong_decoys}.py`;
`experiments/early_warning/e12_early_warning.py`; `experiments/ablations/make_figures.py`. Build tables for val/test/OOD with `build_tables.py` (train uses biweekly days). Total ≈ 3 h on 4 CPU cores.
