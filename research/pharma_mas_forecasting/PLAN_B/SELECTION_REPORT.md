# SELECTION_REPORT (validation only; G2 val, 200 networks, seeds 0 and 1)

Rule (frozen in RESEARCH_DECISIONS.md PB8h): J(c) = mean of the candidate's two largest scenario losses over {complete, f=.25, .5, .75}, mean over horizons and views (basic, deep) and seeds. Guard: complete-information loss may exceed clean by <=0.002 (and bootstrap 95% upper bound <=0.004). Pick the least-masked eligible candidate within one paired-bootstrap SE of the best; if the gain over clean is below one SE, keep clean ('no clear winner'). Masks are hidden signal units (NaN), identical for all candidates. Nothing from planb_pilot/planb_confirm/confirm2/G1 test/holdout_iid was used.

Selected configuration per specialist. n_hide = number of hidden signal units (of n_units).

```
     arm       spec  selected best_by_J within_1SE_least_masked  clear_winner  J_clean  J_selected    gain
 S-fixed    weather     clean     clean                   clean         False  0.17708     0.17708 0.00000
 S-fixed  logistics fixed_nh1 fixed_nh2               fixed_nh1          True  0.17765     0.17598 0.00167
 S-fixed operations fixed_nh6 fixed_nh6               fixed_nh6          True  0.18085     0.17266 0.00819
 S-fixed regulatory fixed_nh4 fixed_nh4               fixed_nh4          True  0.18017     0.17567 0.00450
 S-fixed  financial fixed_nh2 fixed_nh2               fixed_nh2          True  0.18329     0.17668 0.00661
 S-fixed    network fixed_nh3 fixed_nh3               fixed_nh3          True  0.17837     0.17698 0.00138
S-random    weather     clean     clean                   clean         False  0.17708     0.17708 0.00000
S-random  logistics   rand_R1   rand_R1                 rand_R1          True  0.17765     0.17581 0.00184
S-random operations   rand_R2   rand_R3                 rand_R2          True  0.18085     0.17256 0.00829
S-random regulatory   rand_R2   rand_R2                 rand_R2          True  0.18017     0.17532 0.00484
S-random  financial   rand_R1   rand_R2                 rand_R1          True  0.18329     0.17664 0.00666
S-random    network   rand_R1   rand_R2                 rand_R1          True  0.17837     0.17713 0.00124
```

## Full candidate-level J (lower is better); the last column is the complete-information cost relative to clean (guard: <=0.002)

### S-fixed
```
      spec      cand       J  dJ_vs_clean  complete_loss_minus_clean
   weather     clean 0.17708      0.00000                    0.00000
   weather fixed_nh1 0.17716      0.00008                    0.00017
 logistics     clean 0.17765      0.00000                    0.00000
 logistics fixed_nh1 0.17598     -0.00167                    0.00016
 logistics fixed_nh2 0.17593     -0.00173                    0.00169
operations     clean 0.18085      0.00000                    0.00000
operations fixed_nh3 0.17311     -0.00774                    0.00046
operations fixed_nh6 0.17266     -0.00819                    0.00169
operations fixed_nh9 0.17345     -0.00740                    0.00497
regulatory     clean 0.18017      0.00000                    0.00000
regulatory fixed_nh2 0.17763     -0.00254                    0.00019
regulatory fixed_nh4 0.17567     -0.00450                    0.00107
regulatory fixed_nh6 0.17576     -0.00441                    0.00326
 financial     clean 0.18329      0.00000                    0.00000
 financial fixed_nh1 0.17692     -0.00637                    0.00015
 financial fixed_nh2 0.17668     -0.00661                    0.00065
 financial fixed_nh3 0.17702     -0.00627                    0.00141
   network     clean 0.17837      0.00000                    0.00000
   network fixed_nh3 0.17698     -0.00138                    0.00007
   network fixed_nh6 0.17718     -0.00119                    0.00028
   network fixed_nh9 0.17827     -0.00010                    0.00203
```

### S-random
```
      spec    cand       J  dJ_vs_clean  complete_loss_minus_clean
   weather   clean 0.17708      0.00000                    0.00000
   weather rand_R1 0.17713      0.00005                    0.00009
   weather rand_R2 0.17712      0.00004                    0.00010
   weather rand_R3 0.17716      0.00008                    0.00017
 logistics   clean 0.17765      0.00000                    0.00000
 logistics rand_R1 0.17581     -0.00184                    0.00006
 logistics rand_R2 0.17583     -0.00182                    0.00018
 logistics rand_R3 0.17588     -0.00177                    0.00042
operations   clean 0.18085      0.00000                    0.00000
operations rand_R1 0.17276     -0.00809                    0.00038
operations rand_R2 0.17256     -0.00829                    0.00055
operations rand_R3 0.17253     -0.00832                    0.00099
regulatory   clean 0.18017      0.00000                    0.00000
regulatory rand_R1 0.17548     -0.00469                    0.00013
regulatory rand_R2 0.17532     -0.00484                    0.00019
regulatory rand_R3 0.17536     -0.00481                    0.00055
 financial   clean 0.18329      0.00000                    0.00000
 financial rand_R1 0.17664     -0.00666                    0.00015
 financial rand_R2 0.17662     -0.00667                    0.00027
 financial rand_R3 0.17667     -0.00662                    0.00052
   network   clean 0.17837      0.00000                    0.00000
   network rand_R1 0.17713     -0.00124                    0.00012
   network rand_R2 0.17713     -0.00124                    0.00018
   network rand_R3 0.17720     -0.00117                    0.00039
```

Per-scenario losses, AUROC and ECE for every candidate: `results/pilot/selection_scenario_losses.csv`. Candidates excluded by the guard: none were removed in the selected path (eligibility lists in `selection.json`).

## Do specialists prefer different levels?
Yes: S-fixed selected n_hide = 0 (weather), 1/3 units (logistics), 6/12 (operations), 4/8 (regulatory), 2/4 (financial), 3/12 (network). Hidden-unit share differs (0 to 0.5). S-random selected R2 for operations/regulatory, R1 for logistics/financial/network, clean for weather. Weather (2 signal units, only 1 can be hidden) shows no defensible gain: clean retained.

## Arm M (coordinator-level control; specialists are Plan A's CLEAN specialists, not trained on degraded inputs)
Objective frozen in PB8: mean of the two largest validation losses over availability 100/75/50/25 and the single-feed outage of j; reference p=.25.

```
      spec  selected_p  best_p  within_1SE_least  clear  J_p0.0  J_p0.25  J_p0.5  J_p0.75
   weather        0.75    0.75              0.75   True 0.20363  0.18716 0.17001  0.16998
 logistics        0.50    0.50              0.50   True 0.18761  0.18716 0.18537  0.18749
operations        0.00    0.00              0.00   True 0.18440  0.18716 0.18615  0.18652
regulatory        0.25    0.25              0.25  False 0.18811  0.18716 0.18828  0.18829
 financial        0.75    0.75              0.75   True 0.18087  0.18716 0.18672  0.17001
   network        0.00    0.00              0.00   True 0.18429  0.18716 0.18694  0.18618
```

Caution: Arm M's selected vector (.75,.5,0,.25,.75,0) is an unusual per-specialist profile; on the pilot split it performed clearly worse than Plan A D under 25% availability (see TEAM_COMPARISON.md). Its selection uses single-feed outages that only exist for the selected specialist and ignores the other five, so the coordinate search may be exploiting one scenario. Reported as a negative result for this control.
