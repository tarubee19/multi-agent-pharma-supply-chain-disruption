# Cross-generator / cross-family summary (H=30 unless stated; log loss, lower is better)

## Forecasting and robustness to missing feeds (H=30)

| Set | Avail. | A | A_aug | E_aug | D | F | D-A_aug | D-E_aug | A_aug-A (failure-aware gain) |
|---|---|---|---|---|---|---|---|---|---|
| G1 GBM (5 seeds, test) | 100% | 0.1236 | 0.1237 | 0.1238 | 0.1239 | 0.1244 | +0.00020 | +0.00015 | +0.0001 |
| G1 GBM (5 seeds, test) | 75% | 0.1268 | 0.1257 | 0.1257 | 0.1257 | 0.1261 | +0.00004 | +0.00002 | -0.0011 |
| G1 GBM (5 seeds, test) | 50% | 0.1302 | 0.1279 | 0.1279 | 0.1278 | 0.1281 | -0.00014 | -0.00012 | -0.0023 |
| G1 GBM (5 seeds, test) | 25% | 0.1343 | 0.1309 | 0.1309 | 0.1306 | 0.1309 | -0.00027 | -0.00025 | -0.0034 |
| G2 GBM retrain (3 seeds, test) | 100% | 0.1763 | 0.1765 | 0.1763 | 0.1770 | 0.1774 | +0.00052 | +0.00071 | +0.0001 |
| G2 GBM retrain (3 seeds, test) | 75% | 0.1840 | 0.1802 | 0.1801 | 0.1804 | 0.1806 | +0.00022 | +0.00031 | -0.0039 |
| G2 GBM retrain (3 seeds, test) | 50% | 0.1932 | 0.1844 | 0.1844 | 0.1843 | 0.1844 | -0.00007 | -0.00009 | -0.0088 |
| G2 GBM retrain (3 seeds, test) | 25% | 0.2044 | 0.1894 | 0.1894 | 0.1892 | 0.1891 | -0.00019 | -0.00020 | -0.0150 |
| G2 GBM confirm (3 seeds, FRESH split) | 100% | 0.1787 | 0.1787 | 0.1785 | 0.1790 | 0.1793 | +0.00034 | +0.00055 | +0.0000 |
| G2 GBM confirm (3 seeds, FRESH split) | 75% | 0.1872 | 0.1828 | 0.1827 | 0.1827 | 0.1828 | -0.00009 | -0.00002 | -0.0044 |
| G2 GBM confirm (3 seeds, FRESH split) | 50% | 0.1971 | 0.1874 | 0.1874 | 0.1870 | 0.1871 | -0.00037 | -0.00032 | -0.0097 |
| G2 GBM confirm (3 seeds, FRESH split) | 25% | 0.2089 | 0.1929 | 0.1929 | 0.1928 | 0.1925 | -0.00004 | -0.00006 | -0.0161 |
| GRU original (1 seed, fixed budget) | 100% | 0.1257 | 0.1304 | 0.1267 | 0.1243 | 0.1244 | -0.00610 | -0.00243 | +0.0047 |
| GRU original (1 seed, fixed budget) | 75% | 0.1283 | 0.1319 | 0.1284 | 0.1263 | 0.1264 | -0.00566 | -0.00208 | +0.0037 |
| GRU original (1 seed, fixed budget) | 50% | 0.1317 | 0.1334 | 0.1300 | 0.1280 | 0.1282 | -0.00542 | -0.00204 | +0.0017 |
| GRU original (1 seed, fixed budget) | 25% | 0.1386 | 0.1344 | 0.1330 | 0.1307 | 0.1312 | -0.00375 | -0.00230 | -0.0042 |
| GRU fair budget (val-selected) | 100% | 0.1242 | 0.1247 | 0.1241 | 0.1241 | 0.1244 | -0.00058 | +0.00000 | +0.0005 |
| GRU fair budget (val-selected) | 75% | 0.1264 | 0.1267 | 0.1260 | 0.1260 | 0.1262 | -0.00079 | -0.00009 | +0.0004 |
| GRU fair budget (val-selected) | 50% | 0.1288 | 0.1289 | 0.1283 | 0.1278 | 0.1281 | -0.00107 | -0.00051 | +0.0001 |
| GRU fair budget (val-selected) | 25% | 0.1315 | 0.1317 | 0.1312 | 0.1306 | 0.1309 | -0.00110 | -0.00053 | +0.0002 |

## Classification of the 32 primary contrasts per set (Holm over 32; margin = frozen G1 margin)

| Set | superior | inferior | equivalent | inconclusive |
|---|---|---|---|---|
| G1_gbm_5seeds | 0 | 0 | 32 | 0 |
| G2_confirm_FRESH_split | 0 | 2 | 30 | 0 |
| G2_frozen_transfer | 2 | 2 | 5 | 23 |
| G2_gbm_retrain | 0 | 4 | 28 | 0 |
| GRU_fair | 17 | 0 | 15 | 0 |
| GRU_original_1seed | 32 | 0 | 0 | 0 |

## Robustness to corrupted feeds (G1, H=30, 5 seeds, 2 draws; damage difference D - comparator; negative = D less damage; mean over feeds x conditions)

| comparator | mean diff | cells | cells flagged 'practically negligible' |
|---|---|---|---|
| A_aug | -0.00033 | 34 | 23 |
| E_aug | -0.00017 | 34 | 19 |

## Distribution shift
Frozen G1 models scored on G2 test (calibrators from G1 val): AUROC about 0.52-0.56 vs about 0.70 in-distribution; log loss worse than the constant base rate (H30 about 0.22 vs 0.1957). Reported as shift, not as an architectural comparison. `results/final/g2_frozen_consolidated.csv`.

## Computational cost (wall-clock, measured on a shared 4-core container; heavily affected by concurrent jobs, so compare orders of magnitude only)

Specialist-agent fitting time per seed (s), from `logs/q_*train_*.log`: {"G2 GBM": {"q_g2train_0.log": 6042, "q_g2train_1.log": 4278, "q_g2train_2.log": 411}, "GRU fixed": {"q_gru_train_0.log": 317}, "GRU fair": {"q_fair_train_0.log": 996, "q_fair_train_1.log": 2595, "q_fair_train_2.log": 1064}}

## GRU fair-budget convergence and complexity (chosen fits)

| file | fits | median best epoch | share reaching epoch cap (30) | hidden 48 / 96 chosen | median params | total train seconds (both hidden sizes) |
|---|---|---|---|---|---|---|
| fitlog_arch_seed0.json | 44 | 2 | 0.00 | 22 / 22 | 32956 | 1043 |
| fitlog_arch_seed1.json | 44 | 2 | 0.00 | 25 / 19 | 33532 | 2570 |
| fitlog_arch_seed2.json | 44 | 3 | 0.00 | 24 / 20 | 32956 | 1100 |
| fitlog_eaug_seed0.json | 6 | 1 | 0.00 | 2 / 4 | 64348 | 376 |
| fitlog_eaug_seed1.json | 6 | 1 | 0.00 | 1 / 5 | 75436 | 400 |
| fitlog_eaug_seed2.json | 6 | 1 | 0.00 | 4 / 2 | 36412 | 317 |
