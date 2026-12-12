## Findings on `test` (read with the caveats below)

`test` is semi-held-out and synthetic; every setting was frozen from `val`; one run. Intervals are network-cluster
bootstrap or paired bootstrap; only the pre-registered family (spec §18.9) is corrected for multiplicity.

1. **Headline: MAPSC's closed-loop gain is not distinguished from extra stock.** `mapsc_prep_all` leaves 84,609 critical
   units unmet per case; the `val`-fixed non-predictive buffer (floor 1.147, no forecast or agent signal) leaves 83,425.
   MAPSC minus buffer = +2,369 per network (95 % CI -7,314 to +10,621; raw p 0.123, Holm p 0.862). MAPSC is lower on 6
   networks, higher on 12, tied on 12. On `test` the `val` floor under-spends MAPSC by 1.8 % (30.42 M vs 30.97 M). The
   post-hoc spend-matched floor (1.200, within 0.04 % of MAPSC's spend) leaves 82,418, i.e. 4,383 fewer than MAPSC
   (CI -5,354 to +13,292 for MAPSC minus buffer, raw p 0.080; post hoc, not corrected). The critical-medicines-only buffer
   leaves 82,867. Total unmet: MAPSC 172,533, `val`-fixed buffer 167,942, matched buffer 165,956. Conclusion:
   **nothing on `test` shows that MAPSC's forecasting or agent evidence reduces critical unmet demand beyond what extra
   stock gives; the point estimates favour the buffers.** This repeats the `val` finding.
2. **Reactive baseline (secondary, exploratory).** MAPSC leaves 10,519 fewer critical units than reactive recovery
   (CI -22,493 to -1,952, raw p 0.008) at 7.4 % higher spend (+2.1 M per case); the val-fixed buffer beats reactive recovery by
   more (-12,889, raw p < 0.001). Reactive recovery is not better than the default buyer (+1,449 critical units, CI
   -2,599 to +5,548). The perfect-information reference is again no better than the default buyer; no policy is selected.
3. **Forecasting.** At H30 no model is separated from Phase 3 after Holm (smallest raw p: GRU log loss 0.020, Holm
   0.160; AUPRC 0.131 Phase 3, 0.127 logistic, 0.131 LightGBM, 0.129 GRU). Phase 3 is the same model as LightGBM at H30 and
   as logistic at H7/H60. At H14 logistic and LightGBM have higher AUPRC than Phase 3 (+0.018 and +0.024, intervals exclude
   0; exploratory). GRU has higher AUROC at H30 (+0.009, exploratory). Calibration of all models is good (slopes 0.99-1.09).
4. **Detection (test 200-259, 168 events).** M3 detects 0.732 of events at 0.92 false episodes per node-year, M2 0.661 at
   0.69, M1 0.560 at 0.77, local threshold 0.595 at 1.44. M3 minus M1 edge F1 (the pre-registered test): +0.020, raw p
   0.405, Holm 1.0, so **localisation is not distinguished between M3 and M1**. M3 minus M1 detection rate is +0.150
   (CI +0.055 to +0.242, raw p 0.001) but is exploratory and M3 uses more false alarms. At the matched false-alarm level of
   the local threshold (1.44), M1/M2/M3 detect 0.702/0.768/0.786 against 0.595. The Hao rows (†, unreproduced adaptation,
   no better than chance on the 4-tier synthetic check) detect 0.04-0.12 and support no claim.
5. **Evidence quality (Phase 7R defects visible again).** Alert evidence 74,977/74,977 traceable; signal evidence has
   the correct observation time in only 1,494/33,108 items (D2); contradiction flags survive the Coordinator summary in
   23/24 cases; the number guard rejects 18/45 template narratives, 12 of them from the range-parsing fault (D5); only
   87/180 report probabilities lie inside the report's own "interval" (D6, a calibration-bin frequency band).
6. **Gates.** Over the 60 closed loops each LP-type policy had 52 weekly plans rejected by compliance (the same count for
   every policy) and 94-116 rejected by the safety `capacity` check; rejected plans were not executed. `(s,S)` orders audited
   directly by our filter: 0 violations. For the frozen reactive and MAPSC cycle violations are **not measured**, so no
   zero is claimed for them.
