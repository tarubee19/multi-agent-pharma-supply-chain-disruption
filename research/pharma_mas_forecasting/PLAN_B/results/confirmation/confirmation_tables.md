# Confirmation tables (auto-generated; seeds [2, 3, 4, 5], 400 networks, B=4000, delta=0.00173, G2-native delta sensitivity=0.00572)

## Mean log loss (mean over seeds; groups)

```
                       ALL  feed_outage  within_feed_degradation  compound(held out)
A_S_aug            0.15939      0.15946                  0.16049             0.15819
A_aug              0.15981      0.15938                  0.16214             0.15806
D_planA            0.16223      0.15967                  0.16973             0.15813
E_S_aug            0.15928      0.15938                  0.16031             0.15812
E_aug              0.15967      0.15925                  0.16199             0.15792
armM               0.16740      0.17208                  0.16954             0.15901
clean              0.16223      0.15967                  0.16973             0.15813
fixed_common_f50   0.16074      0.16032                  0.16316             0.15889
fixed_individual   0.16056      0.16014                  0.16294             0.15872
random_common_R2   0.16007      0.16002                  0.16172             0.15850
random_individual  0.15993      0.15986                  0.16155             0.15839
```

## Between-seed SD of mean log loss

```
                       ALL  feed_outage  within_feed_degradation  compound(held out)
A_S_aug            0.00003      0.00009                  0.00004             0.00005
A_aug              0.00004      0.00009                  0.00007             0.00007
D_planA            0.00016      0.00019                  0.00027             0.00008
E_S_aug            0.00003      0.00010                  0.00004             0.00006
E_aug              0.00006      0.00011                  0.00006             0.00004
armM               0.00097      0.00223                  0.00019             0.00038
clean              0.00016      0.00019                  0.00027             0.00008
fixed_common_f50   0.00010      0.00022                  0.00011             0.00008
fixed_individual   0.00009      0.00020                  0.00009             0.00010
random_common_R2   0.00014      0.00026                  0.00008             0.00011
random_individual  0.00016      0.00024                  0.00015             0.00012
```

## Per-seed primary endpoint (ALL scenarios)

```
                         2        3        4        5
A_S_aug            0.15943  0.15937  0.15936  0.15940
A_aug              0.15982  0.15975  0.15985  0.15983
D_planA            0.16225  0.16200  0.16228  0.16236
E_S_aug            0.15931  0.15926  0.15924  0.15930
E_aug              0.15969  0.15961  0.15965  0.15974
armM               0.16853  0.16662  0.16790  0.16655
clean              0.16225  0.16200  0.16228  0.16236
fixed_common_f50   0.16076  0.16066  0.16068  0.16088
fixed_individual   0.16050  0.16049  0.16055  0.16069
random_common_R2   0.16011  0.15991  0.16001  0.16025
random_individual  0.15989  0.15983  0.15983  0.16016
```

## AUROC H30 (mean over scenarios in group and seeds)

```
                       ALL  feed_outage  within_feed_degradation  compound(held out)
A_S_aug            0.66088      0.65516                  0.65585             0.67354
A_aug              0.65737      0.65571                  0.64321             0.67374
D_planA            0.64728      0.65275                  0.61678             0.67050
E_S_aug            0.66121      0.65492                  0.65701             0.67379
E_aug              0.65833      0.65618                  0.64531             0.67424
armM               0.64290      0.64367                  0.61748             0.66729
clean              0.64728      0.65275                  0.61678             0.67050
fixed_common_f50   0.65153      0.64836                  0.64140             0.66590
fixed_individual   0.65265      0.64961                  0.64189             0.66746
random_common_R2   0.65517      0.65106                  0.64741             0.66842
random_individual  0.65584      0.65180                  0.64806             0.66900
```

## ECE H30 (10 bins)

```
                       ALL  feed_outage  within_feed_degradation  compound(held out)
A_S_aug            0.00257      0.00198                  0.00315             0.00277
A_aug              0.00258      0.00218                  0.00305             0.00266
D_planA            0.00720      0.00205                  0.01931             0.00198
E_S_aug            0.00239      0.00177                  0.00273             0.00287
E_aug              0.00229      0.00174                  0.00305             0.00224
armM               0.01288      0.01497                  0.01991             0.00306
clean              0.00720      0.00205                  0.01931             0.00198
fixed_common_f50   0.00419      0.00230                  0.00879             0.00213
fixed_individual   0.00410      0.00198                  0.00897             0.00205
random_common_R2   0.00258      0.00226                  0.00322             0.00235
random_individual  0.00244      0.00191                  0.00354             0.00205
```

## PRIMARY family

```
PRIMARY ALL            fixed_individual   - A_S_aug            +0.00117 [+0.00098,+0.00136] seeds +0.00107;+0.00112;+0.00119;+0.00129 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
PRIMARY ALL            fixed_individual   - E_S_aug            +0.00128 [+0.00109,+0.00146] seeds +0.00119;+0.00123;+0.00131;+0.00139 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
PRIMARY ALL            random_individual  - A_S_aug            +0.00054 [+0.00036,+0.00073] seeds +0.00047;+0.00045;+0.00047;+0.00076 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
PRIMARY ALL            random_individual  - E_S_aug            +0.00065 [+0.00048,+0.00083] seeds +0.00059;+0.00056;+0.00059;+0.00086 | Holm p_sup=1.000 p_eq=0.001 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
```

## Masking effect check (team vs clean team, within-feed degradation; need CI upper < -delta for outcome B)

```
fixed_individual: -0.00678 [-0.00743,-0.00616]
random_individual: -0.00818 [-0.00906,-0.00733]
masking effect present beyond delta: True
```

## SECONDARY family (by scenario group)

```
SECONDA feed_outage    fixed_individual   - A_S_aug            +0.00069 [+0.00048,+0.00089] seeds +0.00061;+0.00053;+0.00072;+0.00088 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA feed_outage    fixed_individual   - E_S_aug            +0.00077 [+0.00058,+0.00095] seeds +0.00071;+0.00062;+0.00080;+0.00093 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA feed_outage    random_individual  - A_S_aug            +0.00040 [+0.00019,+0.00063] seeds +0.00037;+0.00022;+0.00037;+0.00066 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA feed_outage    random_individual  - E_S_aug            +0.00048 [+0.00029,+0.00069] seeds +0.00046;+0.00031;+0.00045;+0.00071 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA within_feed_de fixed_individual   - A_S_aug            +0.00245 [+0.00210,+0.00283] seeds +0.00234;+0.00249;+0.00253;+0.00244 | Holm p_sup=1.000 p_eq=1.000 p_inf=0.003 -> INFERIOR (beyond +delta)
SECONDA within_feed_de fixed_individual   - E_S_aug            +0.00264 [+0.00228,+0.00303] seeds +0.00253;+0.00269;+0.00273;+0.00260 | Holm p_sup=1.000 p_eq=1.000 p_inf=0.003 -> INFERIOR (beyond +delta)
SECONDA within_feed_de random_individual  - A_S_aug            +0.00106 [+0.00086,+0.00126] seeds +0.00092;+0.00108;+0.00098;+0.00125 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA within_feed_de random_individual  - E_S_aug            +0.00125 [+0.00105,+0.00146] seeds +0.00111;+0.00129;+0.00118;+0.00141 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA compound(held  fixed_individual   - A_S_aug            +0.00053 [+0.00033,+0.00072] seeds +0.00041;+0.00053;+0.00049;+0.00069 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA compound(held  fixed_individual   - E_S_aug            +0.00061 [+0.00041,+0.00079] seeds +0.00050;+0.00058;+0.00056;+0.00078 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
SECONDA compound(held  random_individual  - A_S_aug            +0.00020 [-0.00001,+0.00042] seeds +0.00015;+0.00013;+0.00010;+0.00042 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta)
SECONDA compound(held  random_individual  - E_S_aug            +0.00027 [+0.00006,+0.00049] seeds +0.00024;+0.00017;+0.00016;+0.00052 | Holm p_sup=1.000 p_eq=0.003 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
```

## DESCRIPTIVE contrasts

```
DESCRIP ALL            fixed_individual   - clean              -0.00167 [-0.00188,-0.00147] seeds -0.00175;-0.00151;-0.00173;-0.00168 | Holm p_sup=1.000 p_eq=1.000 p_inf=1.000 -> inconclusive
DESCRIP ALL            fixed_individual   - fixed_common_f50   -0.00019 [-0.00027,-0.00011] seeds -0.00026;-0.00017;-0.00013;-0.00019 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            fixed_individual   - A_aug              +0.00074 [+0.00058,+0.00090] seeds +0.00067;+0.00074;+0.00070;+0.00086 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            fixed_individual   - E_aug              +0.00088 [+0.00074,+0.00102] seeds +0.00081;+0.00088;+0.00090;+0.00095 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            fixed_individual   - armM               -0.00684 [-0.00805,-0.00578] seeds -0.00803;-0.00613;-0.00734;-0.00587 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP ALL            random_individual  - clean              -0.00230 [-0.00257,-0.00204] seeds -0.00236;-0.00218;-0.00245;-0.00221 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP ALL            random_individual  - random_common_R2   -0.00014 [-0.00021,-0.00008] seeds -0.00021;-0.00009;-0.00019;-0.00009 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            random_individual  - A_aug              +0.00011 [-0.00007,+0.00030] seeds +0.00007;+0.00007;-0.00002;+0.00033 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta)
DESCRIP ALL            random_individual  - E_aug              +0.00025 [+0.00010,+0.00041] seeds +0.00020;+0.00022;+0.00018;+0.00042 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            random_individual  - armM               -0.00747 [-0.00869,-0.00639] seeds -0.00863;-0.00680;-0.00807;-0.00639 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP ALL            random_individual  - fixed_individual   -0.00063 [-0.00075,-0.00051] seeds -0.00060;-0.00067;-0.00072;-0.00053 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            A_S_aug            - A_aug              -0.00043 [-0.00052,-0.00034] seeds -0.00040;-0.00038;-0.00049;-0.00043 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP ALL            E_S_aug            - E_aug              -0.00040 [-0.00049,-0.00031] seeds -0.00038;-0.00035;-0.00041;-0.00044 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    fixed_individual   - clean              +0.00047 [+0.00036,+0.00058] seeds +0.00042;+0.00048;+0.00048;+0.00051 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    fixed_individual   - fixed_common_f50   -0.00018 [-0.00030,-0.00007] seeds -0.00033;-0.00016;-0.00010;-0.00013 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    fixed_individual   - A_aug              +0.00076 [+0.00056,+0.00096] seeds +0.00069;+0.00062;+0.00076;+0.00096 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    fixed_individual   - E_aug              +0.00089 [+0.00070,+0.00107] seeds +0.00081;+0.00076;+0.00094;+0.00106 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    fixed_individual   - armM               -0.01194 [-0.01483,-0.00948] seeds -0.01475;-0.01052;-0.01273;-0.00976 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP feed_outage    random_individual  - clean              +0.00019 [+0.00010,+0.00028] seeds +0.00017;+0.00018;+0.00013;+0.00028 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    random_individual  - random_common_R2   -0.00016 [-0.00024,-0.00008] seeds -0.00024;-0.00008;-0.00019;-0.00011 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    random_individual  - A_aug              +0.00048 [+0.00027,+0.00070] seeds +0.00044;+0.00032;+0.00041;+0.00074 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    random_individual  - E_aug              +0.00061 [+0.00042,+0.00081] seeds +0.00056;+0.00045;+0.00059;+0.00083 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    random_individual  - armM               -0.01222 [-0.01511,-0.00975] seeds -0.01499;-0.01082;-0.01308;-0.00998 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP feed_outage    random_individual  - fixed_individual   -0.00028 [-0.00038,-0.00019] seeds -0.00025;-0.00030;-0.00035;-0.00022 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    A_S_aug            - A_aug              +0.00007 [+0.00001,+0.00013] seeds +0.00007;+0.00010;+0.00004;+0.00008 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP feed_outage    E_S_aug            - E_aug              +0.00013 [+0.00007,+0.00018] seeds +0.00011;+0.00014;+0.00013;+0.00012 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de fixed_individual   - clean              -0.00678 [-0.00743,-0.00616] seeds -0.00691;-0.00632;-0.00704;-0.00687 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP within_feed_de fixed_individual   - fixed_common_f50   -0.00022 [-0.00032,-0.00012] seeds -0.00017;-0.00022;-0.00016;-0.00032 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de fixed_individual   - A_aug              +0.00081 [+0.00054,+0.00108] seeds +0.00074;+0.00093;+0.00074;+0.00081 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de fixed_individual   - E_aug              +0.00096 [+0.00071,+0.00121] seeds +0.00091;+0.00110;+0.00096;+0.00085 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de fixed_individual   - armM               -0.00660 [-0.00721,-0.00601] seeds -0.00675;-0.00622;-0.00670;-0.00672 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP within_feed_de random_individual  - clean              -0.00818 [-0.00906,-0.00733] seeds -0.00833;-0.00772;-0.00859;-0.00806 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP within_feed_de random_individual  - random_common_R2   -0.00017 [-0.00024,-0.00009] seeds -0.00024;-0.00011;-0.00021;-0.00011 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de random_individual  - A_aug              -0.00059 [-0.00085,-0.00033] seeds -0.00068;-0.00047;-0.00081;-0.00038 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de random_individual  - E_aug              -0.00043 [-0.00068,-0.00020] seeds -0.00051;-0.00030;-0.00059;-0.00034 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP within_feed_de random_individual  - armM               -0.00799 [-0.00882,-0.00717] seeds -0.00817;-0.00763;-0.00825;-0.00791 | Holm p_sup=0.013 p_eq=1.000 p_inf=1.000 -> SUPERIOR (beyond -delta)
DESCRIP within_feed_de random_individual  - fixed_individual   -0.00139 [-0.00168,-0.00111] seeds -0.00142;-0.00140;-0.00155;-0.00119 | Holm p_sup=1.000 p_eq=0.133 p_inf=1.000 -> inconclusive (detectable but negligible)
DESCRIP within_feed_de A_S_aug            - A_aug              -0.00164 [-0.00188,-0.00143] seeds -0.00160;-0.00155;-0.00179;-0.00163 | Holm p_sup=1.000 p_eq=1.000 p_inf=1.000 -> inconclusive
DESCRIP within_feed_de E_S_aug            - E_aug              -0.00168 [-0.00194,-0.00144] seeds -0.00162;-0.00159;-0.00177;-0.00175 | Holm p_sup=1.000 p_eq=1.000 p_inf=1.000 -> inconclusive
DESCRIP compound(held  fixed_individual   - clean              +0.00060 [+0.00046,+0.00072] seeds +0.00050;+0.00064;+0.00065;+0.00060 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  fixed_individual   - fixed_common_f50   -0.00017 [-0.00026,-0.00008] seeds -0.00024;-0.00012;-0.00013;-0.00016 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  fixed_individual   - A_aug              +0.00066 [+0.00050,+0.00082] seeds +0.00059;+0.00070;+0.00060;+0.00076 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  fixed_individual   - E_aug              +0.00080 [+0.00064,+0.00095] seeds +0.00070;+0.00082;+0.00079;+0.00089 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  fixed_individual   - armM               -0.00029 [-0.00067,+0.00007] seeds -0.00035;-0.00019;-0.00079;+0.00018 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta)
DESCRIP compound(held  random_individual  - clean              +0.00026 [+0.00018,+0.00034] seeds +0.00024;+0.00023;+0.00025;+0.00033 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  random_individual  - random_common_R2   -0.00011 [-0.00017,-0.00005] seeds -0.00014;-0.00008;-0.00015;-0.00005 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  random_individual  - A_aug              +0.00033 [+0.00015,+0.00051] seeds +0.00033;+0.00029;+0.00020;+0.00050 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  random_individual  - E_aug              +0.00047 [+0.00031,+0.00063] seeds +0.00044;+0.00041;+0.00040;+0.00063 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  random_individual  - armM               -0.00062 [-0.00104,-0.00023] seeds -0.00061;-0.00060;-0.00119;-0.00009 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  random_individual  - fixed_individual   -0.00033 [-0.00044,-0.00022] seeds -0.00026;-0.00041;-0.00040;-0.00027 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  A_S_aug            - A_aug              +0.00013 [+0.00006,+0.00021] seeds +0.00018;+0.00016;+0.00011;+0.00008 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
DESCRIP compound(held  E_S_aug            - E_aug              +0.00020 [+0.00011,+0.00028] seeds +0.00020;+0.00024;+0.00023;+0.00011 | Holm p_sup=1.000 p_eq=0.013 p_inf=1.000 -> equivalent (within +-delta) (detectable but negligible)
```

## OUTCOME (rule in CONFIRMATION_PROTOCOL.md section 5): **B**

superior-to-both per team: {'fixed_individual': False, 'random_individual': False}; any inconclusive primary: False
