## Mean log loss by scenario group (lower is better; mean over horizons, 2 seeds)

```
group                              clean_complete  feed_outage  within_feed_degradation  compound_outage(held out)  ALL_scenarios
a                                                                                                                                
A_S_aug                                   0.15832      0.16364                  0.16505                    0.16244        0.16370
A_aug                                     0.15826      0.16361                  0.16694                    0.16232        0.16422
D_planA                                   0.15855      0.16356                  0.17523                    0.16212        0.16663
E_S_aug                                   0.15814      0.16358                  0.16485                    0.16237        0.16360
E_aug                                     0.15803      0.16346                  0.16682                    0.16218        0.16409
armM                                      0.15857      0.17331                  0.17524                    0.16265        0.17069
clean                                     0.15855      0.16356                  0.17523                    0.16212        0.16663
fixed_common_f25                          0.15882      0.16384                  0.16872                    0.16239        0.16487
fixed_common_f50                          0.15942      0.16437                  0.16829                    0.16306        0.16515
fixed_common_f75                          0.16066      0.16524                  0.16947                    0.16413        0.16617
fixed_individual                          0.15911      0.16403                  0.16810                    0.16277        0.16487
fixed_individual_minus_financial          0.15892      0.16392                  0.16956                    0.16263        0.16523
fixed_individual_minus_logistics          0.15908      0.16398                  0.16875                    0.16274        0.16504
fixed_individual_minus_network            0.15910      0.16403                  0.16835                    0.16278        0.16495
fixed_individual_minus_operations         0.15884      0.16379                  0.17162                    0.16239        0.16572
fixed_individual_minus_regulatory         0.15903      0.16393                  0.16916                    0.16269        0.16513
random_common_R1                          0.15876      0.16375                  0.16625                    0.16236        0.16409
random_common_R2                          0.15886      0.16387                  0.16625                    0.16248        0.16417
random_common_R3                          0.15908      0.16410                  0.16643                    0.16276        0.16440
random_individual                         0.15874      0.16374                  0.16616                    0.16238        0.16406
```

## Per-scenario log loss

```
                                   avail100  avail75  avail50  avail25    deg25    deg50    deg75  down_external  down_compliance  down_internal
A_S_aug                             0.15832  0.16146  0.16511  0.16967  0.16175  0.16516  0.16823        0.16233          0.16160        0.16339
A_aug                               0.15826  0.16146  0.16510  0.16959  0.16301  0.16741  0.17039        0.16251          0.16155        0.16288
D_planA                             0.15855  0.16146  0.16485  0.16938  0.16642  0.17599  0.18328        0.16236          0.16177        0.16224
E_S_aug                             0.15814  0.16137  0.16509  0.16970  0.16156  0.16496  0.16804        0.16223          0.16180        0.16308
E_aug                               0.15803  0.16129  0.16497  0.16956  0.16274  0.16730  0.17043        0.16229          0.16165        0.16262
armM                                0.15857  0.16195  0.16885  0.20390  0.16646  0.17602  0.18323        0.16235          0.16185        0.16376
clean                               0.15855  0.16146  0.16485  0.16938  0.16642  0.17599  0.18328        0.16236          0.16177        0.16224
fixed_common_f25                    0.15882  0.16183  0.16512  0.16958  0.16327  0.16869  0.17419        0.16270          0.16197        0.16250
fixed_common_f50                    0.15942  0.16240  0.16568  0.16997  0.16375  0.16838  0.17273        0.16340          0.16248        0.16328
fixed_common_f75                    0.16066  0.16347  0.16646  0.17037  0.16499  0.16956  0.17384        0.16495          0.16333        0.16409
fixed_individual                    0.15911  0.16204  0.16529  0.16968  0.16346  0.16827  0.17257        0.16343          0.16218        0.16271
fixed_individual_minus_financial    0.15892  0.16191  0.16522  0.16963  0.16372  0.16954  0.17543        0.16320          0.16218        0.16252
fixed_individual_minus_logistics    0.15908  0.16200  0.16522  0.16962  0.16387  0.16903  0.17335        0.16344          0.16214        0.16263
fixed_individual_minus_network      0.15910  0.16204  0.16529  0.16967  0.16355  0.16843  0.17308        0.16345          0.16218        0.16272
fixed_individual_minus_operations   0.15884  0.16173  0.16505  0.16954  0.16478  0.17198  0.17811        0.16264          0.16178        0.16274
fixed_individual_minus_regulatory   0.15903  0.16194  0.16517  0.16958  0.16407  0.16945  0.17396        0.16335          0.16221        0.16251
random_common_R1                    0.15876  0.16172  0.16502  0.16951  0.16282  0.16637  0.16957        0.16262          0.16196        0.16251
random_common_R2                    0.15886  0.16184  0.16517  0.16961  0.16298  0.16643  0.16933        0.16277          0.16205        0.16262
random_common_R3                    0.15908  0.16209  0.16540  0.16982  0.16316  0.16651  0.16963        0.16324          0.16219        0.16286
random_individual                   0.15874  0.16169  0.16500  0.16952  0.16284  0.16636  0.16927        0.16276          0.16192        0.16248
```

## Per-scenario AUROC (H30)

```
                                   avail100  avail75  avail50  avail25   deg25   deg50   deg75  down_external  down_compliance  down_internal
A_S_aug                              0.6935   0.6768   0.6520   0.6087  0.6746  0.6567  0.6303         0.6684           0.6789         0.6732
A_aug                                0.6945   0.6782   0.6535   0.6104  0.6691  0.6443  0.6160         0.6682           0.6796         0.6747
D_planA                              0.6932   0.6786   0.6571   0.6154  0.6552  0.6211  0.5827         0.6713           0.6785         0.6766
E_S_aug                              0.6945   0.6783   0.6525   0.6073  0.6757  0.6580  0.6329         0.6710           0.6769         0.6733
E_aug                                0.6954   0.6791   0.6543   0.6080  0.6709  0.6473  0.6152         0.6700           0.6780         0.6756
armM                                 0.6931   0.6732   0.6493   0.5962  0.6563  0.6227  0.5813         0.6714           0.6784         0.6657
clean                                0.6932   0.6786   0.6571   0.6154  0.6552  0.6211  0.5827         0.6713           0.6785         0.6766
fixed_common_f25                     0.6931   0.6772   0.6564   0.6150  0.6697  0.6453  0.6091         0.6709           0.6784         0.6759
fixed_common_f50                     0.6906   0.6737   0.6510   0.6100  0.6684  0.6470  0.6173         0.6649           0.6750         0.6716
fixed_common_f75                     0.6862   0.6680   0.6460   0.6051  0.6591  0.6383  0.6107         0.6542           0.6721         0.6689
fixed_individual                     0.6919   0.6755   0.6531   0.6130  0.6688  0.6485  0.6202         0.6646           0.6776         0.6754
fixed_individual_minus_financial     0.6929   0.6767   0.6540   0.6137  0.6680  0.6458  0.6134         0.6657           0.6777         0.6763
fixed_individual_minus_logistics     0.6919   0.6757   0.6539   0.6132  0.6654  0.6423  0.6145         0.6648           0.6773         0.6755
fixed_individual_minus_network       0.6922   0.6757   0.6535   0.6133  0.6687  0.6478  0.6169         0.6648           0.6772         0.6750
fixed_individual_minus_operations    0.6923   0.6773   0.6553   0.6141  0.6642  0.6384  0.5991         0.6697           0.6788         0.6754
fixed_individual_minus_regulatory    0.6924   0.6764   0.6543   0.6132  0.6649  0.6408  0.6162         0.6648           0.6776         0.6759
random_common_R1                     0.6927   0.6770   0.6557   0.6142  0.6709  0.6503  0.6220         0.6691           0.6778         0.6750
random_common_R2                     0.6928   0.6766   0.6551   0.6134  0.6695  0.6495  0.6211         0.6699           0.6775         0.6761
random_common_R3                     0.6914   0.6743   0.6524   0.6108  0.6683  0.6499  0.6228         0.6657           0.6762         0.6728
random_individual                    0.6926   0.6772   0.6557   0.6135  0.6706  0.6505  0.6248         0.6686           0.6774         0.6758
```

## Paired differences A - B (negative = A better), 95% network-bootstrap CI


### feed_outage

```
fixed_individual       vs clean              +0.00047 [+0.00037, +0.00057]  seeds:0.00055;0.00040
fixed_individual       vs fixed_common_f50   -0.00034 [-0.00041, -0.00027]  seeds:-0.00034;-0.00034
fixed_individual       vs fixed_common_f25   +0.00019 [+0.00011, +0.00027]  seeds:0.00025;0.00014
fixed_individual       vs fixed_common_f75   -0.00121 [-0.00137, -0.00106]  seeds:-0.00124;-0.00118
fixed_individual       vs D_planA            +0.00047 [+0.00037, +0.00057]  seeds:0.00055;0.00040
fixed_individual       vs armM               -0.00928 [-0.01103, -0.00763]  seeds:-0.00684;-0.01173
fixed_individual       vs A_aug              +0.00043 [+0.00027, +0.00059]  seeds:0.00043;0.00042
fixed_individual       vs E_aug              +0.00057 [+0.00041, +0.00072]  seeds:0.00054;0.00060
fixed_individual       vs A_S_aug            +0.00039 [+0.00022, +0.00057]  seeds:0.00041;0.00037
fixed_individual       vs E_S_aug            +0.00046 [+0.00029, +0.00062]  seeds:0.00043;0.00048
random_individual      vs clean              +0.00018 [+0.00011, +0.00024]  seeds:0.00019;0.00016
random_individual      vs random_common_R2   -0.00014 [-0.00019, -0.00009]  seeds:-0.00011;-0.00016
random_individual      vs random_common_R1   -0.00002 [-0.00007, +0.00004]  seeds:-0.00000;-0.00003
random_individual      vs random_common_R3   -0.00036 [-0.00045, -0.00028]  seeds:-0.00040;-0.00033
random_individual      vs D_planA            +0.00018 [+0.00011, +0.00024]  seeds:0.00019;0.00016
random_individual      vs armM               -0.00958 [-0.01132, -0.00789]  seeds:-0.00719;-0.01196
random_individual      vs A_aug              +0.00013 [-0.00002, +0.00028]  seeds:0.00007;0.00019
random_individual      vs E_aug              +0.00027 [+0.00012, +0.00042]  seeds:0.00018;0.00036
random_individual      vs A_S_aug            +0.00010 [-0.00008, +0.00027]  seeds:0.00005;0.00014
random_individual      vs E_S_aug            +0.00016 [-0.00001, +0.00032]  seeds:0.00007;0.00025
random_individual      vs fixed_individual   -0.00029 [-0.00038, -0.00022]  seeds:-0.00035;-0.00023
armM                   vs D_planA            +0.00975 [+0.00810, +0.01148]  seeds:0.00739;0.01212
clean                  vs D_planA            +0.00000 [+0.00000, +0.00000]  seeds:0.00000;0.00000
fixed_common_f50       vs clean              +0.00081 [+0.00069, +0.00093]  seeds:0.00089;0.00073
A_S_aug                vs A_aug              +0.00004 [-0.00003, +0.00010]  seeds:0.00002;0.00005
E_S_aug                vs E_aug              +0.00011 [+0.00005, +0.00018]  seeds:0.00011;0.00011
```

### within_feed_degradation

```
fixed_individual       vs clean              -0.00713 [-0.00765, -0.00658]  seeds:-0.00667;-0.00760
fixed_individual       vs fixed_common_f50   -0.00019 [-0.00025, -0.00013]  seeds:-0.00009;-0.00028
fixed_individual       vs fixed_common_f25   -0.00062 [-0.00071, -0.00052]  seeds:-0.00028;-0.00095
fixed_individual       vs fixed_common_f75   -0.00137 [-0.00151, -0.00122]  seeds:-0.00126;-0.00147
fixed_individual       vs D_planA            -0.00713 [-0.00765, -0.00658]  seeds:-0.00667;-0.00760
fixed_individual       vs armM               -0.00714 [-0.00768, -0.00659]  seeds:-0.00711;-0.00716
fixed_individual       vs A_aug              +0.00116 [+0.00084, +0.00147]  seeds:0.00116;0.00116
fixed_individual       vs E_aug              +0.00128 [+0.00100, +0.00155]  seeds:0.00124;0.00132
fixed_individual       vs A_S_aug            +0.00305 [+0.00264, +0.00347]  seeds:0.00317;0.00293
fixed_individual       vs E_S_aug            +0.00325 [+0.00283, +0.00367]  seeds:0.00333;0.00317
random_individual      vs clean              -0.00908 [-0.00985, -0.00826]  seeds:-0.00864;-0.00951
random_individual      vs random_common_R2   -0.00009 [-0.00014, -0.00004]  seeds:-0.00006;-0.00012
random_individual      vs random_common_R1   -0.00010 [-0.00016, -0.00004]  seeds:-0.00006;-0.00014
random_individual      vs random_common_R3   -0.00028 [-0.00036, -0.00020]  seeds:-0.00017;-0.00039
random_individual      vs D_planA            -0.00908 [-0.00985, -0.00826]  seeds:-0.00864;-0.00951
random_individual      vs armM               -0.00908 [-0.00987, -0.00828]  seeds:-0.00908;-0.00907
random_individual      vs A_aug              -0.00078 [-0.00099, -0.00057]  seeds:-0.00081;-0.00075
random_individual      vs E_aug              -0.00067 [-0.00087, -0.00047]  seeds:-0.00074;-0.00059
random_individual      vs A_S_aug            +0.00111 [+0.00094, +0.00128]  seeds:0.00120;0.00102
random_individual      vs E_S_aug            +0.00130 [+0.00113, +0.00148]  seeds:0.00135;0.00125
random_individual      vs fixed_individual   -0.00194 [-0.00224, -0.00165]  seeds:-0.00198;-0.00191
armM                   vs D_planA            +0.00000 [-0.00006, +0.00006]  seeds:0.00044;-0.00043
clean                  vs D_planA            +0.00000 [+0.00000, +0.00000]  seeds:0.00000;0.00000
fixed_common_f50       vs clean              -0.00694 [-0.00748, -0.00639]  seeds:-0.00658;-0.00731
A_S_aug                vs A_aug              -0.00189 [-0.00213, -0.00167]  seeds:-0.00201;-0.00178
E_S_aug                vs E_aug              -0.00197 [-0.00223, -0.00172]  seeds:-0.00209;-0.00184
```

### compound_outage(held out)

```
fixed_individual       vs clean              +0.00065 [+0.00054, +0.00076]  seeds:0.00068;0.00062
fixed_individual       vs fixed_common_f50   -0.00028 [-0.00035, -0.00022]  seeds:-0.00030;-0.00027
fixed_individual       vs fixed_common_f25   +0.00038 [+0.00030, +0.00046]  seeds:0.00039;0.00037
fixed_individual       vs fixed_common_f75   -0.00135 [-0.00151, -0.00120]  seeds:-0.00144;-0.00126
fixed_individual       vs D_planA            +0.00065 [+0.00054, +0.00076]  seeds:0.00068;0.00062
fixed_individual       vs armM               +0.00012 [+0.00001, +0.00023]  seeds:0.00007;0.00018
fixed_individual       vs A_aug              +0.00046 [+0.00031, +0.00061]  seeds:0.00039;0.00052
fixed_individual       vs E_aug              +0.00059 [+0.00044, +0.00074]  seeds:0.00053;0.00064
fixed_individual       vs A_S_aug            +0.00033 [+0.00017, +0.00051]  seeds:0.00030;0.00036
fixed_individual       vs E_S_aug            +0.00041 [+0.00024, +0.00058]  seeds:0.00033;0.00048
random_individual      vs clean              +0.00026 [+0.00019, +0.00033]  seeds:0.00031;0.00021
random_individual      vs random_common_R2   -0.00010 [-0.00014, -0.00005]  seeds:-0.00008;-0.00011
random_individual      vs random_common_R1   +0.00002 [-0.00003, +0.00007]  seeds:0.00006;-0.00002
random_individual      vs random_common_R3   -0.00038 [-0.00047, -0.00030]  seeds:-0.00035;-0.00041
random_individual      vs D_planA            +0.00026 [+0.00019, +0.00033]  seeds:0.00031;0.00021
random_individual      vs armM               -0.00027 [-0.00035, -0.00018]  seeds:-0.00031;-0.00023
random_individual      vs A_aug              +0.00007 [-0.00007, +0.00022]  seeds:0.00002;0.00012
random_individual      vs E_aug              +0.00020 [+0.00007, +0.00034]  seeds:0.00016;0.00024
random_individual      vs A_S_aug            -0.00005 [-0.00022, +0.00012]  seeds:-0.00007;-0.00004
random_individual      vs E_S_aug            +0.00002 [-0.00014, +0.00018]  seeds:-0.00004;0.00008
random_individual      vs fixed_individual   -0.00039 [-0.00047, -0.00031]  seeds:-0.00037;-0.00040
armM                   vs D_planA            +0.00053 [+0.00045, +0.00060]  seeds:0.00062;0.00044
clean                  vs D_planA            +0.00000 [+0.00000, +0.00000]  seeds:0.00000;0.00000
fixed_common_f50       vs clean              +0.00093 [+0.00080, +0.00106]  seeds:0.00098;0.00088
A_S_aug                vs A_aug              +0.00012 [+0.00005, +0.00019]  seeds:0.00009;0.00016
E_S_aug                vs E_aug              +0.00018 [+0.00011, +0.00025]  seeds:0.00020;0.00017
```

### clean_complete

```
fixed_individual       vs clean              +0.00056 [+0.00042, +0.00071]  seeds:0.00068;0.00044
fixed_individual       vs fixed_common_f50   -0.00031 [-0.00041, -0.00022]  seeds:-0.00027;-0.00035
fixed_individual       vs fixed_common_f25   +0.00029 [+0.00017, +0.00040]  seeds:0.00034;0.00024
fixed_individual       vs fixed_common_f75   -0.00155 [-0.00176, -0.00135]  seeds:-0.00163;-0.00147
fixed_individual       vs D_planA            +0.00056 [+0.00042, +0.00071]  seeds:0.00068;0.00044
fixed_individual       vs armM               +0.00054 [+0.00041, +0.00069]  seeds:0.00066;0.00043
fixed_individual       vs A_aug              +0.00085 [+0.00063, +0.00109]  seeds:0.00091;0.00079
fixed_individual       vs E_aug              +0.00108 [+0.00087, +0.00130]  seeds:0.00110;0.00107
fixed_individual       vs A_S_aug            +0.00079 [+0.00055, +0.00105]  seeds:0.00088;0.00070
fixed_individual       vs E_S_aug            +0.00097 [+0.00075, +0.00121]  seeds:0.00103;0.00091
random_individual      vs clean              +0.00019 [+0.00010, +0.00028]  seeds:0.00023;0.00015
random_individual      vs random_common_R2   -0.00012 [-0.00020, -0.00006]  seeds:-0.00012;-0.00013
random_individual      vs random_common_R1   -0.00002 [-0.00011, +0.00005]  seeds:0.00002;-0.00006
random_individual      vs random_common_R3   -0.00034 [-0.00046, -0.00023]  seeds:-0.00034;-0.00034
random_individual      vs D_planA            +0.00019 [+0.00010, +0.00028]  seeds:0.00023;0.00015
random_individual      vs armM               +0.00017 [+0.00008, +0.00026]  seeds:0.00020;0.00014
random_individual      vs A_aug              +0.00048 [+0.00027, +0.00070]  seeds:0.00045;0.00050
random_individual      vs E_aug              +0.00071 [+0.00051, +0.00091]  seeds:0.00064;0.00078
random_individual      vs A_S_aug            +0.00042 [+0.00019, +0.00065]  seeds:0.00043;0.00041
random_individual      vs E_S_aug            +0.00060 [+0.00038, +0.00082]  seeds:0.00058;0.00062
random_individual      vs fixed_individual   -0.00037 [-0.00049, -0.00026]  seeds:-0.00045;-0.00029
armM                   vs D_planA            +0.00002 [-0.00002, +0.00006]  seeds:0.00002;0.00002
clean                  vs D_planA            +0.00000 [+0.00000, +0.00000]  seeds:0.00000;0.00000
fixed_common_f50       vs clean              +0.00087 [+0.00071, +0.00103]  seeds:0.00095;0.00079
A_S_aug                vs A_aug              +0.00006 [-0.00002, +0.00013]  seeds:0.00002;0.00009
E_S_aug                vs E_aug              +0.00011 [+0.00005, +0.00017]  seeds:0.00007;0.00015
```

### ALL_scenarios

```
fixed_individual       vs clean              -0.00176 [-0.00192, -0.00159]  seeds:-0.00158;-0.00194
fixed_individual       vs fixed_common_f50   -0.00028 [-0.00034, -0.00022]  seeds:-0.00025;-0.00030
fixed_individual       vs fixed_common_f25   +0.00001 [-0.00006, +0.00008]  seeds:0.00013;-0.00012
fixed_individual       vs fixed_common_f75   -0.00130 [-0.00144, -0.00117]  seeds:-0.00131;-0.00129
fixed_individual       vs D_planA            -0.00176 [-0.00192, -0.00159]  seeds:-0.00158;-0.00194
fixed_individual       vs armM               -0.00582 [-0.00657, -0.00514]  seeds:-0.00485;-0.00679
fixed_individual       vs A_aug              +0.00066 [+0.00051, +0.00083]  seeds:0.00064;0.00067
fixed_individual       vs E_aug              +0.00079 [+0.00065, +0.00093]  seeds:0.00075;0.00083
fixed_individual       vs A_S_aug            +0.00117 [+0.00100, +0.00136]  seeds:0.00121;0.00114
fixed_individual       vs E_S_aug            +0.00128 [+0.00110, +0.00146]  seeds:0.00127;0.00129
random_individual      vs clean              -0.00257 [-0.00281, -0.00232]  seeds:-0.00242;-0.00272
random_individual      vs random_common_R2   -0.00011 [-0.00015, -0.00007]  seeds:-0.00009;-0.00013
random_individual      vs random_common_R1   -0.00003 [-0.00007, +0.00001]  seeds:0.00000;-0.00006
random_individual      vs random_common_R3   -0.00034 [-0.00042, -0.00028]  seeds:-0.00031;-0.00037
random_individual      vs D_planA            -0.00257 [-0.00281, -0.00232]  seeds:-0.00242;-0.00272
random_individual      vs armM               -0.00663 [-0.00738, -0.00594]  seeds:-0.00569;-0.00757
random_individual      vs A_aug              -0.00016 [-0.00030, -0.00004]  seeds:-0.00021;-0.00012
random_individual      vs E_aug              -0.00003 [-0.00015, +0.00009]  seeds:-0.00010;0.00004
random_individual      vs A_S_aug            +0.00035 [+0.00021, +0.00049]  seeds:0.00036;0.00035
random_individual      vs E_S_aug            +0.00046 [+0.00033, +0.00060]  seeds:0.00042;0.00050
random_individual      vs fixed_individual   -0.00082 [-0.00093, -0.00071]  seeds:-0.00085;-0.00079
armM                   vs D_planA            +0.00406 [+0.00339, +0.00474]  seeds:0.00327;0.00485
clean                  vs D_planA            +0.00000 [+0.00000, +0.00000]  seeds:0.00000;0.00000
fixed_common_f50       vs clean              -0.00148 [-0.00166, -0.00129]  seeds:-0.00132;-0.00163
A_S_aug                vs A_aug              -0.00052 [-0.00061, -0.00043]  seeds:-0.00057;-0.00047
E_S_aug                vs E_aug              -0.00049 [-0.00058, -0.00040]  seeds:-0.00052;-0.00046
```