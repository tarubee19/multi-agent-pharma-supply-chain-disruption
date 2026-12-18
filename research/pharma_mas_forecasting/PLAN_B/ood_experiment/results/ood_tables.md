# OOD tables (auto-generated). seeds [2, 3, 4, 5], 400 networks, B=4000, delta_retro=0.00173 (retrospective, from Plan A G1), delta_G2=0.00572

## Mean log loss (mean over seeds)

```
model          A_S_aug    A_aug  E_S_aug    E_aug    clean  fixed_individual  random_individual
scenario                                                                                       
clean          0.16489  0.16485  0.16470  0.16459  0.16506           0.16558            0.16531
corr_q20       0.16795  0.16842  0.16780  0.16822  0.17127           0.16942            0.16864
corr_q40       0.17109  0.17182  0.17098  0.17169  0.17792           0.17356            0.17206
corr_q60       0.17436  0.17517  0.17433  0.17515  0.18508           0.17765            0.17541
stale_p25_L28  0.16823  0.16828  0.16804  0.16808  0.16866           0.16891            0.16877
stale_p50_L28  0.17199  0.17211  0.17182  0.17194  0.17253           0.17262            0.17258
stale_p75_L28  0.17620  0.17623  0.17608  0.17619  0.17675           0.17674            0.17678
stale_p50_L14  0.16983  0.16985  0.16964  0.16965  0.17026           0.17053            0.17039
stale_p50_L56  0.17454  0.17475  0.17442  0.17465  0.17516           0.17503            0.17508
bias_b15       0.16577  0.16571  0.16564  0.16548  0.16593           0.16645            0.16623
bias_b30       0.16776  0.16761  0.16770  0.16748  0.16790           0.16838            0.16818
bias_b50       0.17116  0.17101  0.17120  0.17101  0.17185           0.17210            0.17205
noise_k25      0.16535  0.16529  0.16504  0.16492  0.16530           0.16580            0.16554
noise_k50      0.16628  0.16614  0.16580  0.16564  0.16586           0.16628            0.16607
noise_k100     0.16851  0.16821  0.16782  0.16753  0.16728           0.16763            0.16756
```

## Between-seed SD of log loss

```
model          A_S_aug    A_aug  E_S_aug    E_aug    clean  fixed_individual  random_individual
scenario                                                                                       
clean          0.00006  0.00008  0.00003  0.00004  0.00006           0.00003            0.00010
corr_q20       0.00038  0.00044  0.00040  0.00045  0.00061           0.00037            0.00041
corr_q40       0.00054  0.00066  0.00058  0.00068  0.00131           0.00051            0.00039
corr_q60       0.00038  0.00040  0.00039  0.00043  0.00099           0.00047            0.00041
stale_p25_L28  0.00013  0.00015  0.00013  0.00012  0.00006           0.00009            0.00010
stale_p50_L28  0.00025  0.00023  0.00025  0.00024  0.00032           0.00027            0.00025
stale_p75_L28  0.00016  0.00018  0.00022  0.00024  0.00022           0.00018            0.00017
stale_p50_L14  0.00018  0.00022  0.00014  0.00015  0.00025           0.00032            0.00030
stale_p50_L56  0.00023  0.00027  0.00023  0.00028  0.00019           0.00018            0.00012
bias_b15       0.00004  0.00007  0.00001  0.00001  0.00005           0.00006            0.00005
bias_b30       0.00003  0.00006  0.00005  0.00005  0.00009           0.00016            0.00015
bias_b50       0.00016  0.00017  0.00013  0.00016  0.00014           0.00054            0.00047
noise_k25      0.00007  0.00008  0.00002  0.00002  0.00004           0.00005            0.00009
noise_k50      0.00010  0.00012  0.00007  0.00007  0.00006           0.00012            0.00005
noise_k100     0.00026  0.00026  0.00008  0.00006  0.00007           0.00020            0.00004
```

## AUROC H30

```
model          A_S_aug   A_aug  E_S_aug   E_aug   clean  fixed_individual  random_individual
scenario                                                                                    
clean           0.6899  0.6906   0.6913  0.6914  0.6890            0.6873             0.6884
corr_q20        0.6725  0.6707   0.6735  0.6715  0.6484            0.6630             0.6692
corr_q40        0.6509  0.6486   0.6521  0.6497  0.6127            0.6329             0.6454
corr_q60        0.6242  0.6209   0.6257  0.6224  0.5823            0.6055             0.6178
stale_p25_L28   0.6745  0.6746   0.6756  0.6752  0.6725            0.6714             0.6724
stale_p50_L28   0.6536  0.6526   0.6550  0.6537  0.6513            0.6511             0.6516
stale_p75_L28   0.6279  0.6278   0.6297  0.6289  0.6271            0.6261             0.6263
stale_p50_L14   0.6658  0.6662   0.6675  0.6668  0.6648            0.6630             0.6645
stale_p50_L56   0.6377  0.6360   0.6393  0.6372  0.6357            0.6358             0.6353
bias_b15        0.6879  0.6889   0.6895  0.6900  0.6876            0.6858             0.6866
bias_b30        0.6814  0.6830   0.6834  0.6848  0.6816            0.6809             0.6810
bias_b50        0.6667  0.6690   0.6681  0.6703  0.6582            0.6619             0.6604
noise_k25       0.6863  0.6868   0.6881  0.6885  0.6865            0.6849             0.6858
noise_k50       0.6818  0.6825   0.6839  0.6847  0.6829            0.6815             0.6826
noise_k100      0.6700  0.6710   0.6723  0.6738  0.6726            0.6716             0.6720
```

## ECE H30 (10 bins)

```
model          A_S_aug   A_aug  E_S_aug   E_aug   clean  fixed_individual  random_individual
scenario                                                                                    
clean           0.0024  0.0024   0.0019  0.0019  0.0021            0.0023             0.0024
corr_q20        0.0023  0.0026   0.0021  0.0030  0.0107            0.0061             0.0037
corr_q40        0.0022  0.0030   0.0029  0.0037  0.0178            0.0101             0.0054
corr_q60        0.0033  0.0039   0.0038  0.0049  0.0249            0.0144             0.0078
stale_p25_L28   0.0031  0.0032   0.0032  0.0033  0.0032            0.0031             0.0032
stale_p50_L28   0.0043  0.0041   0.0044  0.0046  0.0043            0.0039             0.0041
stale_p75_L28   0.0079  0.0074   0.0078  0.0081  0.0081            0.0078             0.0081
stale_p50_L14   0.0035  0.0034   0.0035  0.0035  0.0035            0.0032             0.0036
stale_p50_L56   0.0058  0.0056   0.0062  0.0064  0.0064            0.0060             0.0063
bias_b15        0.0075  0.0071   0.0078  0.0076  0.0072            0.0071             0.0073
bias_b30        0.0122  0.0117   0.0126  0.0125  0.0119            0.0118             0.0121
bias_b50        0.0165  0.0161   0.0170  0.0169  0.0169            0.0172             0.0171
noise_k25       0.0024  0.0022   0.0014  0.0015  0.0016            0.0017             0.0016
noise_k50       0.0040  0.0032   0.0027  0.0024  0.0018            0.0017             0.0019
noise_k100      0.0087  0.0078   0.0076  0.0067  0.0056            0.0055             0.0058
```

## Brier score (mean over horizons)

```
model          A_S_aug   A_aug  E_S_aug   E_aug   clean  fixed_individual  random_individual
scenario                                                                                    
clean           0.0418  0.0418   0.0417  0.0417  0.0418            0.0420             0.0419
corr_q20        0.0425  0.0426   0.0425  0.0426  0.0430            0.0428             0.0427
corr_q40        0.0432  0.0434   0.0431  0.0433  0.0440            0.0436             0.0434
corr_q60        0.0439  0.0441   0.0439  0.0441  0.0450            0.0444             0.0441
stale_p25_L28   0.0426  0.0426   0.0426  0.0426  0.0427            0.0428             0.0427
stale_p50_L28   0.0434  0.0434   0.0434  0.0434  0.0436            0.0436             0.0436
stale_p75_L28   0.0443  0.0443   0.0443  0.0443  0.0445            0.0445             0.0445
stale_p50_L14   0.0429  0.0429   0.0429  0.0429  0.0430            0.0431             0.0431
stale_p50_L56   0.0440  0.0440   0.0440  0.0440  0.0442            0.0442             0.0442
bias_b15        0.0420  0.0420   0.0419  0.0419  0.0420            0.0422             0.0421
bias_b30        0.0423  0.0423   0.0423  0.0423  0.0424            0.0425             0.0425
bias_b50        0.0429  0.0429   0.0430  0.0429  0.0430            0.0431             0.0431
noise_k25       0.0418  0.0418   0.0418  0.0418  0.0419            0.0420             0.0419
noise_k50       0.0420  0.0420   0.0419  0.0419  0.0420            0.0421             0.0420
noise_k100      0.0424  0.0424   0.0423  0.0422  0.0422            0.0423             0.0423
```

## Calibration slope H30 (logit recalibration; 1 = calibrated)

```
model          A_S_aug   A_aug  E_S_aug   E_aug   clean  fixed_individual  random_individual
scenario                                                                                    
clean           1.0120  1.0301   1.0096  1.0142  1.0264            1.0449             1.0318
corr_q20        1.0088  1.0251   0.9829  0.9973  0.9316            1.0229             1.0364
corr_q40        0.9976  1.0092   0.9635  0.9775  0.8447            0.9885             1.0250
corr_q60        0.9945  1.0062   0.9503  0.9693  0.8255            0.9858             1.0345
stale_p25_L28   0.9946  1.0112   0.9892  0.9928  0.9954            1.0116             0.9995
stale_p50_L28   0.9226  0.9339   0.9212  0.9210  0.9133            0.9290             0.9148
stale_p75_L28   0.7825  0.7949   0.7876  0.7865  0.7709            0.7765             0.7679
stale_p50_L14   0.9538  0.9693   0.9536  0.9535  0.9560            0.9680             0.9602
stale_p50_L56   0.8456  0.8556   0.8490  0.8442  0.8259            0.8418             0.8271
bias_b15        1.0593  1.0751   1.0609  1.0660  1.0668            1.0891             1.0718
bias_b30        1.0841  1.0993   1.0913  1.1020  1.0841            1.1023             1.0882
bias_b50        1.0705  1.0861   1.0835  1.0994  1.0479            1.0687             1.0543
noise_k25       1.0019  1.0206   1.0018  1.0064  1.0180            1.0355             1.0213
noise_k50       0.9828  1.0018   0.9863  0.9912  0.9980            1.0149             0.9988
noise_k100      0.9351  0.9505   0.9361  0.9448  0.9564            0.9730             0.9490
```

## Calibration intercept H30 (0 = calibrated)

```
model          A_S_aug   A_aug  E_S_aug   E_aug   clean  fixed_individual  random_individual
scenario                                                                                    
clean           0.0653  0.1131   0.0638  0.0747  0.1106            0.1618             0.1285
corr_q20        0.0604  0.1224  -0.0055  0.0576  0.0513            0.2007             0.1817
corr_q40        0.0375  0.0890  -0.0492  0.0172 -0.0464            0.1978             0.1893
corr_q60        0.0503  0.1008  -0.0653  0.0181  0.0746            0.2985             0.2751
stale_p25_L28   0.0512  0.0974   0.0399  0.0524  0.0563            0.0962             0.0678
stale_p50_L28  -0.1279 -0.0958  -0.1285 -0.1255 -0.1537           -0.1171            -0.1508
stale_p75_L28  -0.5165 -0.4813  -0.4990 -0.4998 -0.5498           -0.5431            -0.5607
stale_p50_L14  -0.0556 -0.0141  -0.0524 -0.0519 -0.0465           -0.0191            -0.0348
stale_p50_L56  -0.3354 -0.3046  -0.3221 -0.3304 -0.3905           -0.3565            -0.3906
bias_b15        0.3437  0.3799   0.3566  0.3665  0.3574            0.4187             0.3750
bias_b30        0.5493  0.5800   0.5848  0.6121  0.5432            0.5928             0.5589
bias_b50        0.6402  0.6745   0.6994  0.7466  0.5819            0.6566             0.6110
noise_k25       0.0043  0.0561   0.0156  0.0309  0.0734            0.1212             0.0858
noise_k50      -0.0940 -0.0385  -0.0700 -0.0484 -0.0110            0.0333            -0.0038
noise_k100     -0.2969 -0.2504  -0.2883 -0.2488 -0.1846           -0.1489            -0.2036
```

## Contrasts, delta = retro_delta_0.00173

### PRIMARY (Holm over 20)

```
corr_q40       random_individual  - clean              -0.00586 [-0.00705,-0.00483] seeds -0.00729;-0.00492;-0.00572;-0.00550 | Holm p_sup=0.005 p_eq=1.000 p_inf=1.000 -> SUPERIOR
corr_q40       random_individual  - A_S_aug            +0.00097 [+0.00069,+0.00125] seeds +0.00077;+0.00116;+0.00079;+0.00116 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       random_individual  - E_S_aug            +0.00108 [+0.00078,+0.00139] seeds +0.00080;+0.00134;+0.00092;+0.00128 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       A_S_aug            - A_aug              -0.00073 [-0.00094,-0.00053] seeds -0.00095;-0.00065;-0.00063;-0.00068 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       E_S_aug            - E_aug              -0.00072 [-0.00091,-0.00053] seeds -0.00088;-0.00063;-0.00068;-0.00067 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  random_individual  - clean              +0.00005 [-0.00007,+0.00016] seeds -0.00003;+0.00000;+0.00006;+0.00015 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
stale_p50_L28  random_individual  - A_S_aug            +0.00058 [+0.00035,+0.00081] seeds +0.00064;+0.00051;+0.00053;+0.00066 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  random_individual  - E_S_aug            +0.00076 [+0.00055,+0.00097] seeds +0.00080;+0.00065;+0.00078;+0.00080 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  A_S_aug            - A_aug              -0.00011 [-0.00019,-0.00003] seeds -0.00006;-0.00015;-0.00010;-0.00013 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  E_S_aug            - E_aug              -0.00012 [-0.00019,-0.00005] seeds -0.00011;-0.00011;-0.00011;-0.00014 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       random_individual  - clean              +0.00029 [+0.00009,+0.00048] seeds +0.00002;+0.00052;+0.00037;+0.00024 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       random_individual  - A_S_aug            +0.00043 [+0.00014,+0.00072] seeds +0.00022;+0.00057;+0.00051;+0.00041 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       random_individual  - E_S_aug            +0.00049 [+0.00018,+0.00079] seeds +0.00022;+0.00062;+0.00066;+0.00045 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       A_S_aug            - A_aug              +0.00015 [+0.00007,+0.00023] seeds +0.00011;+0.00017;+0.00012;+0.00019 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       E_S_aug            - E_aug              +0.00021 [+0.00013,+0.00030] seeds +0.00023;+0.00026;+0.00013;+0.00024 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      random_individual  - clean              +0.00021 [+0.00011,+0.00030] seeds +0.00019;+0.00023;+0.00021;+0.00018 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      random_individual  - A_S_aug            -0.00021 [-0.00046,+0.00006] seeds -0.00012;-0.00027;-0.00025;-0.00018 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
noise_k50      random_individual  - E_S_aug            +0.00027 [+0.00004,+0.00052] seeds +0.00026;+0.00023;+0.00034;+0.00026 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      A_S_aug            - A_aug              +0.00013 [+0.00005,+0.00022] seeds +0.00017;+0.00017;+0.00009;+0.00010 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      E_S_aug            - E_aug              +0.00016 [+0.00009,+0.00023] seeds +0.00018;+0.00018;+0.00013;+0.00016 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
```

### SECONDARY other severities (Holm over 50)

```
corr_q20       random_individual  - clean              -0.00263 [-0.00314,-0.00216] seeds -0.00307;-0.00244;-0.00240;-0.00260 | Holm p_sup=0.024 p_eq=1.000 p_inf=1.000 -> SUPERIOR
corr_q20       random_individual  - A_S_aug            +0.00069 [+0.00039,+0.00100] seeds +0.00047;+0.00090;+0.00056;+0.00084 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       random_individual  - E_S_aug            +0.00084 [+0.00054,+0.00116] seeds +0.00059;+0.00106;+0.00073;+0.00099 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       A_S_aug            - A_aug              -0.00047 [-0.00062,-0.00033] seeds -0.00051;-0.00053;-0.00037;-0.00048 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       E_S_aug            - E_aug              -0.00042 [-0.00057,-0.00027] seeds -0.00043;-0.00050;-0.00032;-0.00043 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       random_individual  - clean              -0.00966 [-0.01086,-0.00852] seeds -0.01023;-0.00857;-0.01043;-0.00942 | Holm p_sup=0.012 p_eq=1.000 p_inf=1.000 -> SUPERIOR
corr_q60       random_individual  - A_S_aug            +0.00106 [+0.00075,+0.00136] seeds +0.00071;+0.00134;+0.00102;+0.00114 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       random_individual  - E_S_aug            +0.00108 [+0.00074,+0.00140] seeds +0.00069;+0.00141;+0.00104;+0.00118 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       A_S_aug            - A_aug              -0.00081 [-0.00101,-0.00062] seeds -0.00093;-0.00073;-0.00081;-0.00078 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       E_S_aug            - E_aug              -0.00082 [-0.00102,-0.00062] seeds -0.00088;-0.00076;-0.00086;-0.00078 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  random_individual  - clean              +0.00012 [+0.00002,+0.00021] seeds +0.00009;+0.00008;+0.00016;+0.00013 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  random_individual  - A_S_aug            +0.00054 [+0.00028,+0.00081] seeds +0.00061;+0.00035;+0.00054;+0.00068 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  random_individual  - E_S_aug            +0.00073 [+0.00048,+0.00098] seeds +0.00078;+0.00055;+0.00072;+0.00087 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  A_S_aug            - A_aug              -0.00005 [-0.00014,+0.00004] seeds -0.00001;-0.00006;-0.00005;-0.00009 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p25_L28  E_S_aug            - E_aug              -0.00004 [-0.00012,+0.00005] seeds -0.00001;-0.00003;+0.00000;-0.00010 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p75_L28  random_individual  - clean              +0.00003 [-0.00010,+0.00014] seeds -0.00010;+0.00011;+0.00003;+0.00007 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p75_L28  random_individual  - A_S_aug            +0.00057 [+0.00033,+0.00081] seeds +0.00056;+0.00054;+0.00052;+0.00068 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p75_L28  random_individual  - E_S_aug            +0.00069 [+0.00047,+0.00093] seeds +0.00065;+0.00060;+0.00075;+0.00077 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p75_L28  A_S_aug            - A_aug              -0.00002 [-0.00012,+0.00008] seeds +0.00002;-0.00005;+0.00005;-0.00012 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p75_L28  E_S_aug            - E_aug              -0.00010 [-0.00018,-0.00002] seeds -0.00010;-0.00009;-0.00006;-0.00016 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  random_individual  - clean              +0.00013 [+0.00002,+0.00023] seeds +0.00009;+0.00009;+0.00009;+0.00022 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  random_individual  - A_S_aug            +0.00056 [+0.00030,+0.00082] seeds +0.00046;+0.00042;+0.00055;+0.00079 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  random_individual  - E_S_aug            +0.00075 [+0.00047,+0.00104] seeds +0.00058;+0.00058;+0.00082;+0.00103 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  A_S_aug            - A_aug              -0.00002 [-0.00011,+0.00007] seeds +0.00004;-0.00007;+0.00001;-0.00005 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p50_L14  E_S_aug            - E_aug              -0.00001 [-0.00009,+0.00006] seeds +0.00000;+0.00002;+0.00000;-0.00007 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p50_L56  random_individual  - clean              -0.00007 [-0.00022,+0.00006] seeds -0.00023;-0.00010;-0.00001;+0.00004 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p50_L56  random_individual  - A_S_aug            +0.00054 [+0.00025,+0.00083] seeds +0.00027;+0.00062;+0.00055;+0.00073 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L56  random_individual  - E_S_aug            +0.00066 [+0.00040,+0.00092] seeds +0.00043;+0.00066;+0.00073;+0.00082 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L56  A_S_aug            - A_aug              -0.00021 [-0.00031,-0.00011] seeds -0.00025;-0.00023;-0.00015;-0.00020 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L56  E_S_aug            - E_aug              -0.00023 [-0.00032,-0.00013] seeds -0.00027;-0.00024;-0.00013;-0.00027 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       random_individual  - clean              +0.00030 [+0.00019,+0.00041] seeds +0.00020;+0.00037;+0.00034;+0.00031 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       random_individual  - A_S_aug            +0.00046 [+0.00020,+0.00073] seeds +0.00043;+0.00046;+0.00043;+0.00050 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       random_individual  - E_S_aug            +0.00059 [+0.00034,+0.00085] seeds +0.00051;+0.00057;+0.00063;+0.00065 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       A_S_aug            - A_aug              +0.00006 [-0.00002,+0.00015] seeds +0.00012;+0.00004;+0.00007;+0.00003 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
bias_b15       E_S_aug            - E_aug              +0.00015 [+0.00008,+0.00023] seeds +0.00018;+0.00015;+0.00015;+0.00013 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b50       random_individual  - clean              +0.00020 [-0.00032,+0.00072] seeds -0.00016;+0.00081;+0.00060;-0.00045 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
bias_b50       random_individual  - A_S_aug            +0.00089 [+0.00029,+0.00147] seeds +0.00060;+0.00139;+0.00142;+0.00016 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b50       random_individual  - E_S_aug            +0.00085 [+0.00027,+0.00143] seeds +0.00046;+0.00136;+0.00138;+0.00022 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b50       A_S_aug            - A_aug              +0.00015 [-0.00006,+0.00044] seeds -0.00009;+0.00011;+0.00002;+0.00058 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
bias_b50       E_S_aug            - E_aug              +0.00019 [+0.00006,+0.00032] seeds +0.00008;+0.00031;+0.00006;+0.00031 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k25      random_individual  - clean              +0.00024 [+0.00013,+0.00034] seeds +0.00015;+0.00027;+0.00027;+0.00027 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k25      random_individual  - A_S_aug            +0.00019 [-0.00007,+0.00047] seeds +0.00013;+0.00014;+0.00018;+0.00033 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
noise_k25      random_individual  - E_S_aug            +0.00050 [+0.00025,+0.00076] seeds +0.00037;+0.00048;+0.00055;+0.00060 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k25      A_S_aug            - A_aug              +0.00006 [-0.00003,+0.00014] seeds +0.00011;+0.00007;+0.00005;-0.00000 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
noise_k25      E_S_aug            - E_aug              +0.00012 [+0.00005,+0.00019] seeds +0.00012;+0.00011;+0.00015;+0.00011 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     random_individual  - clean              +0.00029 [+0.00017,+0.00040] seeds +0.00030;+0.00039;+0.00021;+0.00026 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     random_individual  - A_S_aug            -0.00095 [-0.00132,-0.00062] seeds -0.00077;-0.00079;-0.00138;-0.00085 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     random_individual  - E_S_aug            -0.00026 [-0.00051,-0.00000] seeds -0.00023;-0.00022;-0.00042;-0.00016 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     A_S_aug            - A_aug              +0.00030 [+0.00019,+0.00041] seeds +0.00032;+0.00035;+0.00035;+0.00019 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     E_S_aug            - E_aug              +0.00030 [+0.00022,+0.00038] seeds +0.00029;+0.00033;+0.00033;+0.00025 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
```

### REFERENCE clean input (Holm over 5)

```
clean          random_individual  - clean              +0.00026 [+0.00016,+0.00036] seeds +0.00023;+0.00023;+0.00024;+0.00032 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
clean          random_individual  - A_S_aug            +0.00042 [+0.00015,+0.00071] seeds +0.00043;+0.00032;+0.00037;+0.00058 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
clean          random_individual  - E_S_aug            +0.00062 [+0.00035,+0.00089] seeds +0.00058;+0.00050;+0.00062;+0.00077 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
clean          A_S_aug            - A_aug              +0.00004 [-0.00005,+0.00013] seeds +0.00009;+0.00001;+0.00007;-0.00002 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent
clean          E_S_aug            - E_aug              +0.00011 [+0.00003,+0.00018] seeds +0.00013;+0.00011;+0.00014;+0.00005 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
```

### SECONDARY S-fixed (Holm over 20)

```
corr_q40       fixed_individual   - clean              -0.00436 [-0.00534,-0.00353] seeds -0.00562;-0.00356;-0.00411;-0.00415 | Holm p_sup=0.005 p_eq=1.000 p_inf=1.000 -> SUPERIOR
corr_q40       fixed_individual   - A_S_aug            +0.00247 [+0.00213,+0.00283] seeds +0.00244;+0.00253;+0.00240;+0.00251 | Holm p_sup=1.000 p_eq=1.000 p_inf=0.005 -> INFERIOR
corr_q40       fixed_individual   - E_S_aug            +0.00258 [+0.00224,+0.00294] seeds +0.00247;+0.00271;+0.00253;+0.00262 | Holm p_sup=1.000 p_eq=1.000 p_inf=0.005 -> INFERIOR
corr_q40       fixed_individual   - random_individual  +0.00150 [+0.00123,+0.00179] seeds +0.00167;+0.00136;+0.00162;+0.00135 | Holm p_sup=1.000 p_eq=0.218 p_inf=1.000 -> inconclusive
stale_p50_L28  fixed_individual   - clean              +0.00009 [-0.00006,+0.00024] seeds -0.00002;+0.00008;+0.00020;+0.00010 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
stale_p50_L28  fixed_individual   - A_S_aug            +0.00063 [+0.00039,+0.00085] seeds +0.00065;+0.00058;+0.00067;+0.00060 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  fixed_individual   - E_S_aug            +0.00080 [+0.00058,+0.00102] seeds +0.00081;+0.00073;+0.00092;+0.00074 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  fixed_individual   - random_individual  +0.00004 [-0.00008,+0.00017] seeds +0.00001;+0.00007;+0.00014;-0.00005 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
bias_b30       fixed_individual   - clean              +0.00048 [+0.00032,+0.00064] seeds +0.00039;+0.00046;+0.00041;+0.00065 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       fixed_individual   - A_S_aug            +0.00062 [+0.00033,+0.00091] seeds +0.00059;+0.00050;+0.00055;+0.00083 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       fixed_individual   - E_S_aug            +0.00068 [+0.00039,+0.00096] seeds +0.00059;+0.00055;+0.00070;+0.00086 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       fixed_individual   - random_individual  +0.00019 [-0.00004,+0.00041] seeds +0.00037;-0.00006;+0.00004;+0.00041 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
noise_k50      fixed_individual   - clean              +0.00042 [+0.00026,+0.00057] seeds +0.00041;+0.00033;+0.00043;+0.00049 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      fixed_individual   - A_S_aug            +0.00000 [-0.00028,+0.00029] seeds +0.00010;-0.00017;-0.00004;+0.00012 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
noise_k50      fixed_individual   - E_S_aug            +0.00048 [+0.00022,+0.00074] seeds +0.00048;+0.00032;+0.00055;+0.00057 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      fixed_individual   - random_individual  +0.00021 [+0.00007,+0.00034] seeds +0.00022;+0.00010;+0.00021;+0.00031 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - clean              +0.00052 [+0.00038,+0.00067] seeds +0.00052;+0.00056;+0.00050;+0.00049 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - A_S_aug            +0.00068 [+0.00041,+0.00095] seeds +0.00072;+0.00064;+0.00062;+0.00075 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - E_S_aug            +0.00088 [+0.00062,+0.00114] seeds +0.00087;+0.00083;+0.00087;+0.00094 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - random_individual  +0.00026 [+0.00014,+0.00039] seeds +0.00029;+0.00033;+0.00026;+0.00017 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
```

### Interpretation flags (headline severities), delta = retro_delta_0.00173

```
mechanism      headline  team_masking_helps_A  team_beats_both_matched  matched_centralised_not_beaten_C  centralised_masking_helps  neither_generalises_D  B_masking_not_beyond_training
     corr      corr_q40                  True                    False                              True                      False                  False                          False
    stale stale_p50_L28                 False                    False                              True                      False                   True                           True
     bias      bias_b30                 False                    False                              True                      False                   True                           True
    noise     noise_k50                 False                    False                              True                      False                   True                           True
```

## Contrasts, delta = g2_delta_0.0057

### PRIMARY (Holm over 20)

```
corr_q40       random_individual  - clean              -0.00586 [-0.00705,-0.00483] seeds -0.00729;-0.00492;-0.00572;-0.00550 | Holm p_sup=1.000 p_eq=0.573 p_inf=1.000 -> inconclusive
corr_q40       random_individual  - A_S_aug            +0.00097 [+0.00069,+0.00125] seeds +0.00077;+0.00116;+0.00079;+0.00116 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       random_individual  - E_S_aug            +0.00108 [+0.00078,+0.00139] seeds +0.00080;+0.00134;+0.00092;+0.00128 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       A_S_aug            - A_aug              -0.00073 [-0.00094,-0.00053] seeds -0.00095;-0.00065;-0.00063;-0.00068 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       E_S_aug            - E_aug              -0.00072 [-0.00091,-0.00053] seeds -0.00088;-0.00063;-0.00068;-0.00067 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  random_individual  - clean              +0.00005 [-0.00007,+0.00016] seeds -0.00003;+0.00000;+0.00006;+0.00015 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
stale_p50_L28  random_individual  - A_S_aug            +0.00058 [+0.00035,+0.00081] seeds +0.00064;+0.00051;+0.00053;+0.00066 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  random_individual  - E_S_aug            +0.00076 [+0.00055,+0.00097] seeds +0.00080;+0.00065;+0.00078;+0.00080 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  A_S_aug            - A_aug              -0.00011 [-0.00019,-0.00003] seeds -0.00006;-0.00015;-0.00010;-0.00013 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  E_S_aug            - E_aug              -0.00012 [-0.00019,-0.00005] seeds -0.00011;-0.00011;-0.00011;-0.00014 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       random_individual  - clean              +0.00029 [+0.00009,+0.00048] seeds +0.00002;+0.00052;+0.00037;+0.00024 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       random_individual  - A_S_aug            +0.00043 [+0.00014,+0.00072] seeds +0.00022;+0.00057;+0.00051;+0.00041 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       random_individual  - E_S_aug            +0.00049 [+0.00018,+0.00079] seeds +0.00022;+0.00062;+0.00066;+0.00045 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       A_S_aug            - A_aug              +0.00015 [+0.00007,+0.00023] seeds +0.00011;+0.00017;+0.00012;+0.00019 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       E_S_aug            - E_aug              +0.00021 [+0.00013,+0.00030] seeds +0.00023;+0.00026;+0.00013;+0.00024 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      random_individual  - clean              +0.00021 [+0.00011,+0.00030] seeds +0.00019;+0.00023;+0.00021;+0.00018 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      random_individual  - A_S_aug            -0.00021 [-0.00046,+0.00006] seeds -0.00012;-0.00027;-0.00025;-0.00018 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
noise_k50      random_individual  - E_S_aug            +0.00027 [+0.00004,+0.00052] seeds +0.00026;+0.00023;+0.00034;+0.00026 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      A_S_aug            - A_aug              +0.00013 [+0.00005,+0.00022] seeds +0.00017;+0.00017;+0.00009;+0.00010 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      E_S_aug            - E_aug              +0.00016 [+0.00009,+0.00023] seeds +0.00018;+0.00018;+0.00013;+0.00016 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
```

### SECONDARY other severities (Holm over 50)

```
corr_q20       random_individual  - clean              -0.00263 [-0.00314,-0.00216] seeds -0.00307;-0.00244;-0.00240;-0.00260 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       random_individual  - A_S_aug            +0.00069 [+0.00039,+0.00100] seeds +0.00047;+0.00090;+0.00056;+0.00084 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       random_individual  - E_S_aug            +0.00084 [+0.00054,+0.00116] seeds +0.00059;+0.00106;+0.00073;+0.00099 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       A_S_aug            - A_aug              -0.00047 [-0.00062,-0.00033] seeds -0.00051;-0.00053;-0.00037;-0.00048 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q20       E_S_aug            - E_aug              -0.00042 [-0.00057,-0.00027] seeds -0.00043;-0.00050;-0.00032;-0.00043 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       random_individual  - clean              -0.00966 [-0.01086,-0.00852] seeds -0.01023;-0.00857;-0.01043;-0.00942 | Holm p_sup=0.012 p_eq=1.000 p_inf=1.000 -> SUPERIOR
corr_q60       random_individual  - A_S_aug            +0.00106 [+0.00075,+0.00136] seeds +0.00071;+0.00134;+0.00102;+0.00114 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       random_individual  - E_S_aug            +0.00108 [+0.00074,+0.00140] seeds +0.00069;+0.00141;+0.00104;+0.00118 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       A_S_aug            - A_aug              -0.00081 [-0.00101,-0.00062] seeds -0.00093;-0.00073;-0.00081;-0.00078 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q60       E_S_aug            - E_aug              -0.00082 [-0.00102,-0.00062] seeds -0.00088;-0.00076;-0.00086;-0.00078 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  random_individual  - clean              +0.00012 [+0.00002,+0.00021] seeds +0.00009;+0.00008;+0.00016;+0.00013 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  random_individual  - A_S_aug            +0.00054 [+0.00028,+0.00081] seeds +0.00061;+0.00035;+0.00054;+0.00068 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  random_individual  - E_S_aug            +0.00073 [+0.00048,+0.00098] seeds +0.00078;+0.00055;+0.00072;+0.00087 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p25_L28  A_S_aug            - A_aug              -0.00005 [-0.00014,+0.00004] seeds -0.00001;-0.00006;-0.00005;-0.00009 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p25_L28  E_S_aug            - E_aug              -0.00004 [-0.00012,+0.00005] seeds -0.00001;-0.00003;+0.00000;-0.00010 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p75_L28  random_individual  - clean              +0.00003 [-0.00010,+0.00014] seeds -0.00010;+0.00011;+0.00003;+0.00007 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p75_L28  random_individual  - A_S_aug            +0.00057 [+0.00033,+0.00081] seeds +0.00056;+0.00054;+0.00052;+0.00068 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p75_L28  random_individual  - E_S_aug            +0.00069 [+0.00047,+0.00093] seeds +0.00065;+0.00060;+0.00075;+0.00077 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p75_L28  A_S_aug            - A_aug              -0.00002 [-0.00012,+0.00008] seeds +0.00002;-0.00005;+0.00005;-0.00012 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p75_L28  E_S_aug            - E_aug              -0.00010 [-0.00018,-0.00002] seeds -0.00010;-0.00009;-0.00006;-0.00016 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  random_individual  - clean              +0.00013 [+0.00002,+0.00023] seeds +0.00009;+0.00009;+0.00009;+0.00022 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  random_individual  - A_S_aug            +0.00056 [+0.00030,+0.00082] seeds +0.00046;+0.00042;+0.00055;+0.00079 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  random_individual  - E_S_aug            +0.00075 [+0.00047,+0.00104] seeds +0.00058;+0.00058;+0.00082;+0.00103 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L14  A_S_aug            - A_aug              -0.00002 [-0.00011,+0.00007] seeds +0.00004;-0.00007;+0.00001;-0.00005 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p50_L14  E_S_aug            - E_aug              -0.00001 [-0.00009,+0.00006] seeds +0.00000;+0.00002;+0.00000;-0.00007 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p50_L56  random_individual  - clean              -0.00007 [-0.00022,+0.00006] seeds -0.00023;-0.00010;-0.00001;+0.00004 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
stale_p50_L56  random_individual  - A_S_aug            +0.00054 [+0.00025,+0.00083] seeds +0.00027;+0.00062;+0.00055;+0.00073 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L56  random_individual  - E_S_aug            +0.00066 [+0.00040,+0.00092] seeds +0.00043;+0.00066;+0.00073;+0.00082 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L56  A_S_aug            - A_aug              -0.00021 [-0.00031,-0.00011] seeds -0.00025;-0.00023;-0.00015;-0.00020 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L56  E_S_aug            - E_aug              -0.00023 [-0.00032,-0.00013] seeds -0.00027;-0.00024;-0.00013;-0.00027 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       random_individual  - clean              +0.00030 [+0.00019,+0.00041] seeds +0.00020;+0.00037;+0.00034;+0.00031 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       random_individual  - A_S_aug            +0.00046 [+0.00020,+0.00073] seeds +0.00043;+0.00046;+0.00043;+0.00050 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       random_individual  - E_S_aug            +0.00059 [+0.00034,+0.00085] seeds +0.00051;+0.00057;+0.00063;+0.00065 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b15       A_S_aug            - A_aug              +0.00006 [-0.00002,+0.00015] seeds +0.00012;+0.00004;+0.00007;+0.00003 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
bias_b15       E_S_aug            - E_aug              +0.00015 [+0.00008,+0.00023] seeds +0.00018;+0.00015;+0.00015;+0.00013 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b50       random_individual  - clean              +0.00020 [-0.00032,+0.00072] seeds -0.00016;+0.00081;+0.00060;-0.00045 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
bias_b50       random_individual  - A_S_aug            +0.00089 [+0.00029,+0.00147] seeds +0.00060;+0.00139;+0.00142;+0.00016 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b50       random_individual  - E_S_aug            +0.00085 [+0.00027,+0.00143] seeds +0.00046;+0.00136;+0.00138;+0.00022 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b50       A_S_aug            - A_aug              +0.00015 [-0.00006,+0.00044] seeds -0.00009;+0.00011;+0.00002;+0.00058 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
bias_b50       E_S_aug            - E_aug              +0.00019 [+0.00006,+0.00032] seeds +0.00008;+0.00031;+0.00006;+0.00031 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k25      random_individual  - clean              +0.00024 [+0.00013,+0.00034] seeds +0.00015;+0.00027;+0.00027;+0.00027 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k25      random_individual  - A_S_aug            +0.00019 [-0.00007,+0.00047] seeds +0.00013;+0.00014;+0.00018;+0.00033 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
noise_k25      random_individual  - E_S_aug            +0.00050 [+0.00025,+0.00076] seeds +0.00037;+0.00048;+0.00055;+0.00060 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k25      A_S_aug            - A_aug              +0.00006 [-0.00003,+0.00014] seeds +0.00011;+0.00007;+0.00005;-0.00000 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent
noise_k25      E_S_aug            - E_aug              +0.00012 [+0.00005,+0.00019] seeds +0.00012;+0.00011;+0.00015;+0.00011 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     random_individual  - clean              +0.00029 [+0.00017,+0.00040] seeds +0.00030;+0.00039;+0.00021;+0.00026 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     random_individual  - A_S_aug            -0.00095 [-0.00132,-0.00062] seeds -0.00077;-0.00079;-0.00138;-0.00085 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     random_individual  - E_S_aug            -0.00026 [-0.00051,-0.00000] seeds -0.00023;-0.00022;-0.00042;-0.00016 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     A_S_aug            - A_aug              +0.00030 [+0.00019,+0.00041] seeds +0.00032;+0.00035;+0.00035;+0.00019 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k100     E_S_aug            - E_aug              +0.00030 [+0.00022,+0.00038] seeds +0.00029;+0.00033;+0.00033;+0.00025 | Holm p_sup=1.000 p_eq=0.012 p_inf=1.000 -> equivalent (detectable but negligible)
```

### REFERENCE clean input (Holm over 5)

```
clean          random_individual  - clean              +0.00026 [+0.00016,+0.00036] seeds +0.00023;+0.00023;+0.00024;+0.00032 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
clean          random_individual  - A_S_aug            +0.00042 [+0.00015,+0.00071] seeds +0.00043;+0.00032;+0.00037;+0.00058 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
clean          random_individual  - E_S_aug            +0.00062 [+0.00035,+0.00089] seeds +0.00058;+0.00050;+0.00062;+0.00077 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
clean          A_S_aug            - A_aug              +0.00004 [-0.00005,+0.00013] seeds +0.00009;+0.00001;+0.00007;-0.00002 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent
clean          E_S_aug            - E_aug              +0.00011 [+0.00003,+0.00018] seeds +0.00013;+0.00011;+0.00014;+0.00005 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (detectable but negligible)
```

### SECONDARY S-fixed (Holm over 20)

```
corr_q40       fixed_individual   - clean              -0.00436 [-0.00534,-0.00353] seeds -0.00562;-0.00356;-0.00411;-0.00415 | Holm p_sup=1.000 p_eq=0.006 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       fixed_individual   - A_S_aug            +0.00247 [+0.00213,+0.00283] seeds +0.00244;+0.00253;+0.00240;+0.00251 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       fixed_individual   - E_S_aug            +0.00258 [+0.00224,+0.00294] seeds +0.00247;+0.00271;+0.00253;+0.00262 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
corr_q40       fixed_individual   - random_individual  +0.00150 [+0.00123,+0.00179] seeds +0.00167;+0.00136;+0.00162;+0.00135 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  fixed_individual   - clean              +0.00009 [-0.00006,+0.00024] seeds -0.00002;+0.00008;+0.00020;+0.00010 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
stale_p50_L28  fixed_individual   - A_S_aug            +0.00063 [+0.00039,+0.00085] seeds +0.00065;+0.00058;+0.00067;+0.00060 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  fixed_individual   - E_S_aug            +0.00080 [+0.00058,+0.00102] seeds +0.00081;+0.00073;+0.00092;+0.00074 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
stale_p50_L28  fixed_individual   - random_individual  +0.00004 [-0.00008,+0.00017] seeds +0.00001;+0.00007;+0.00014;-0.00005 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
bias_b30       fixed_individual   - clean              +0.00048 [+0.00032,+0.00064] seeds +0.00039;+0.00046;+0.00041;+0.00065 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       fixed_individual   - A_S_aug            +0.00062 [+0.00033,+0.00091] seeds +0.00059;+0.00050;+0.00055;+0.00083 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       fixed_individual   - E_S_aug            +0.00068 [+0.00039,+0.00096] seeds +0.00059;+0.00055;+0.00070;+0.00086 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
bias_b30       fixed_individual   - random_individual  +0.00019 [-0.00004,+0.00041] seeds +0.00037;-0.00006;+0.00004;+0.00041 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
noise_k50      fixed_individual   - clean              +0.00042 [+0.00026,+0.00057] seeds +0.00041;+0.00033;+0.00043;+0.00049 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      fixed_individual   - A_S_aug            +0.00000 [-0.00028,+0.00029] seeds +0.00010;-0.00017;-0.00004;+0.00012 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent
noise_k50      fixed_individual   - E_S_aug            +0.00048 [+0.00022,+0.00074] seeds +0.00048;+0.00032;+0.00055;+0.00057 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
noise_k50      fixed_individual   - random_individual  +0.00021 [+0.00007,+0.00034] seeds +0.00022;+0.00010;+0.00021;+0.00031 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - clean              +0.00052 [+0.00038,+0.00067] seeds +0.00052;+0.00056;+0.00050;+0.00049 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - A_S_aug            +0.00068 [+0.00041,+0.00095] seeds +0.00072;+0.00064;+0.00062;+0.00075 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - E_S_aug            +0.00088 [+0.00062,+0.00114] seeds +0.00087;+0.00083;+0.00087;+0.00094 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
clean          fixed_individual   - random_individual  +0.00026 [+0.00014,+0.00039] seeds +0.00029;+0.00033;+0.00026;+0.00017 | Holm p_sup=1.000 p_eq=0.005 p_inf=1.000 -> equivalent (detectable but negligible)
```

### Interpretation flags (headline severities), delta = g2_delta_0.0057

```
mechanism      headline  team_masking_helps_A  team_beats_both_matched  matched_centralised_not_beaten_C  centralised_masking_helps  neither_generalises_D  B_masking_not_beyond_training
     corr      corr_q40                 False                    False                              True                      False                   True                           True
    stale stale_p50_L28                 False                    False                              True                      False                   True                           True
     bias      bias_b30                 False                    False                              True                      False                   True                           True
    noise     noise_k50                 False                    False                              True                      False                   True                           True
```

## Brier contrasts at headline severity (descriptive, no delta)

```
                a       b      scenario      diff        lo        hi                          seed_diffs
random_individual   clean      corr_q40 -0.000649 -0.000784 -0.000529 -0.00080;-0.00055;-0.00065;-0.00059
random_individual A_S_aug      corr_q40  0.000227  0.000145  0.000310 +0.00015;+0.00031;+0.00018;+0.00027
random_individual E_S_aug      corr_q40  0.000260  0.000175  0.000347 +0.00018;+0.00034;+0.00022;+0.00031
          A_S_aug   A_aug      corr_q40 -0.000202 -0.000254 -0.000153 -0.00023;-0.00022;-0.00017;-0.00018
          E_S_aug   E_aug      corr_q40 -0.000199 -0.000250 -0.000150 -0.00022;-0.00022;-0.00018;-0.00018
random_individual   clean stale_p50_L28  0.000021 -0.000008  0.000049 +0.00000;+0.00001;+0.00003;+0.00004
random_individual A_S_aug stale_p50_L28  0.000176  0.000117  0.000231 +0.00019;+0.00015;+0.00017;+0.00018
random_individual E_S_aug stale_p50_L28  0.000209  0.000149  0.000268 +0.00023;+0.00017;+0.00023;+0.00020
          A_S_aug   A_aug stale_p50_L28 -0.000018 -0.000039  0.000002 -0.00001;-0.00003;-0.00002;-0.00002
          E_S_aug   E_aug stale_p50_L28 -0.000014 -0.000033  0.000004 -0.00001;-0.00002;-0.00001;-0.00001
random_individual   clean      bias_b30  0.000087  0.000046  0.000127 +0.00004;+0.00013;+0.00010;+0.00007
random_individual A_S_aug      bias_b30  0.000110  0.000032  0.000185 +0.00006;+0.00014;+0.00011;+0.00013
random_individual E_S_aug      bias_b30  0.000120  0.000039  0.000199 +0.00007;+0.00014;+0.00014;+0.00013
          A_S_aug   A_aug      bias_b30  0.000005 -0.000013  0.000023 -0.00000;+0.00001;-0.00000;+0.00001
          E_S_aug   E_aug      bias_b30  0.000039  0.000020  0.000058 +0.00004;+0.00004;+0.00003;+0.00004
random_individual   clean     noise_k50  0.000058  0.000032  0.000085 +0.00005;+0.00007;+0.00006;+0.00006
random_individual A_S_aug     noise_k50  0.000013 -0.000063  0.000088 +0.00001;+0.00001;-0.00001;+0.00004
random_individual E_S_aug     noise_k50  0.000090  0.000017  0.000165 +0.00007;+0.00009;+0.00010;+0.00010
          A_S_aug   A_aug     noise_k50  0.000018 -0.000005  0.000041 +0.00003;+0.00002;+0.00002;+0.00000
          E_S_aug   E_aug     noise_k50  0.000040  0.000019  0.000060 +0.00004;+0.00004;+0.00003;+0.00005
```
