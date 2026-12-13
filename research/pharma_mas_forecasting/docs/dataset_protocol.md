# Dataset protocol
* Benchmark: PharmaNet-Disrupt v2, regenerated with `python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 4`;
  content hashes match `mapsc/sim2/MANIFEST_v2_content.json` (257/257 files, 0 mismatches).
* Splits and sizes verified: see `data/reports/dataset_verification.json`.
* Hidden truth (`true_*`, `label_*`, `node_health`, events, shortages) is used only to build labels and evaluation targets,
  never as model input; as-of invariance verified by deleting every record observed after t0 (max feature difference 0).
* Extension **v2x** `holdout_iid`: 400 IID networks with fresh seeds (`experiments/baselines/gen_holdout.py`), no seed overlap with
  any existing split; evaluated once at the end.
* Development history: `test` networks 0–399 were used for Phase 3/7R *reporting*; 0–29 for Phase 7R development; OOD splits for
  Phase 3 reporting. None was used for tuning here, but they are not "untouched" – hence the holdout.
