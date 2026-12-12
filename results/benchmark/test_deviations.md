## Departures and disclosures (`test` run)

* **Order of events.** Spec §18.9 was written before any `test` file was read by benchmark code. One earlier attempt to
  look at the `test` event table before the amendment was blocked by the permission system and read nothing.
* **Nothing selected on `test`.** Models, calibrators, thresholds, configurations, `(s,S)` and both buffer floors come
  from `val`. The warning threshold for each forecasting model is the `val` value.
* **Refits.** LightGBM was refitted on `train` with the `val`-chosen settings and reproduced its cached `val`
  predictions exactly. Logistic L2 differs slightly (mean absolute difference <= 4e-4, max 0.052 at H14, `val` log loss
  within 2e-5), a solver non-determinism; its `val` calibrator was kept. GRU weights were loaded from `val` training and
  reproduce the cached `val` predictions to float precision.
* **Not repeated on `test`:** single-decision gap diagnosis, the 15-network gate check, `(s,S)` tuning, the Hao
  4-tier fidelity check (a simulator test), `mapsc_prep_high_risk` (the two MAPSC arms were within 0.03 % of spend and equal
  on critical unmet units on `val`).
* **Post-hoc rows.** `buffer_uniform_matched` (target arm `mapsc_prep_all`; the first probe k = 1.2 was within 0.5 %, so no
  further probe was needed) and `buffer_critical` (k = 1.170 from `val`) are post-hoc diagnostics outside the Holm family.
* **Scale difference.** `test` networks spend about 43 % more than the `val` set (30.97 M vs 21.70 M for MAPSC), so
  the `val`-fixed floor under-spends MAPSC on `test` by 1.8 %. The pre-registered primary comparison uses it as fixed.
* **Detection.** M3 - M1 detection rate is significant at raw p 0.001 but is exploratory and not in the pre-registered
  family; the pre-registered localisation test is not significant. The matched-false-alarm table keeps the `val` rule
  (thresholds above the false-episode peak).
* **Evidence quality** used 30 `test` networks (200-229), one day, 60 networks of recorded traces; wording quality was not
  rated by humans. Evidence-weight sensitivity rows use the `val`-selected thresholds.
* **Runs.** Evidence recording and the closed loops were resumed several times after command time-outs (results are
  appended per run and were never recomputed). Some idle worker processes left by the timed-out commands could not be
  terminated; they do not affect results.
* **Harness code added for the final run** (new files only): `BENCH_UNLOCK_TEST` unlock in `mapsc/benchmarks/data.py`,
  `make_net`/`GRUForecaster.load` in `mapsc/benchmarks/forecasting.py`, `experiments/bench_final_forecasting.py`,
  `bench_final_recovery.py`, `diagnose_final.py`, and split parameters in the evidence, detection, recovery and
  evidence-quality scripts (their `val` behaviour is unchanged).
