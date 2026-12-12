## Main findings (val only, exploratory unless listed under Multiplicity)

1. **Our Hao et al. implementation does not reproduce the paper.** On the paper-style simulator, corrected to the
   paper's fulfilment and replenishment rules, it detects 0.53 of disruptions against 0.55 expected by chance (paper
   0.80). The val results for `beat_adapted` (0.09) and the privileged `beat_oracle_inv` (0.16) therefore describe
   **this implementation**, not the published method, and are not evidence that MAPSC beats Hao et al. The paper leaves
   the products per tier, exogenous supply, initial stock, window, embedding and thresholds open; its overlap score
   compares firm sets from different tiers. We cannot tell which of these causes the gap, or whether the method itself
   does.
2. **MAPSC without evidence (M1) does not detect more events than the local threshold** (0.53 vs 0.54, difference
   -0.07 per network, 95 % CI -0.19 to +0.04). It does so with about half the false episodes (0.82 vs 1.57 per
   node-year), higher alert precision (0.51 vs 0.30) and better edge F1.
3. **Evidence and confirmation add some detection.** M3 detects 0.73 against 0.53 for M1, with more false episodes
   (0.98 vs 0.82), lower supplier hit@1 (0.35 vs 0.41) and lower edge precision. M3 includes alerts raised on
   confirmation, so part of this is detection after reports arrive, not prediction. The detection difference has a
   95 % CI above zero but no test (too many ties); its edge-F1 gain is not significant after Holm (p = 0.19).
4. **No chance-level reference exists for the val detection rates.** With a +/-60 day window, a detector that alerts
   often will match many events by chance; the local threshold's median lead of 54 days may largely be that.
5. **Forecasting: no model is clearly better at H30** (the primary horizon): AUPRC 0.126-0.133, log loss
   0.1300-0.1305, no difference significant after Holm. At **H14 the frozen Phase 3 model trails** logistic and
   LightGBM (AUPRC 0.086 vs 0.112 and 0.117; differences -0.027 and -0.031, 95 % CIs below zero). The GRU has the
   lowest log loss at all four horizons by small margins, but much lower AUPRC at H7 (0.093 vs 0.114). Phase 3 is the same model type as the logistic baseline at H7
   and H60, and identical to LightGBM at H30, so those pairs are not independent comparisons.
6. **The planned-vs-executed shortage gap is mostly unknown future events.** Executed unmet demand is 1.52 times
   planned (95 % CI 1.25-1.89). It is 0.98 when the planner is given all true supply events, and stays about 1.5 when
   given only true demand, loss or duration. The recovery decision itself changed executed unmet demand by under 1 %.
7. **Frozen evidence handling has measurable faults** (30 val networks): signal evidence carries the correct
   observation time in 5 % of items (D2); the Coordinator summary loses 5 of 30 injected missing-data flags and 6 of 26
   injected contradictions (D1); 8 of 28 template narratives fail the number guard because it misreads ranges (D5);
   63 of 112 reported probabilities lie outside the "model interval", which is a calibration-bin frequency (D6).

8. **MAPSC's reduction in critical unmet units is not distinguishable from extra stock.** MAPSC with preparedness
   leaves 54,281 critical units unmet per case against 58,111 for reactive recovery (-6.6 %, Holm p < 0.001), at 5.1 %
   more spend. But a **spend-matched buffer** that uses no forecast or agent signal (one constant stock floor of 1.147 on
   every product, same frozen reactive workflow and gates) leaves 55,286: MAPSC is 2,011 lower per network, 95 % CI
   -5,496 to +816, Holm p = 1.0. A critical-medicines-only buffer (floor 1.17) gives 54,798. On total unmet units the
   uniform buffer equals MAPSC (104,032 vs 104,053). So the val gain over reactive recovery is what extra stock alone
   delivers; this run gives no evidence that prediction or agent evidence adds to it. The buffer was defined and
   calibrated (on spend only) after the MAPSC result was known; human acceptance is simulated; 30 networks, one val
   set. It does not show MAPSC is useless: MAPSC also acts only where it expects risk, and a hand-set buffer needs the
   right level, which here was found using MAPSC's own spend.
9. **Reactive recovery alone did not beat doing nothing.** The frozen Recovery LP left 2.0 % more total units unmet than
   the Default Buyer (95 % CI above zero) and cost 0.3 % less; critical unmet +1.8 % (CI includes zero, no test). Even
   the perfect-information reference (true events and demand) was 1.1 % worse on total units, so it is not an upper
   bound and the weakness is unlikely to be forecast error alone. The cause was not isolated.
10. **(s,S) did not beat the Default Buyer** on units and cost more; its settings were fixed beforehand on val 130-149.
11. **Gates in the closed loop:** the frozen Recovery LP sent 563 weekly plans to the gates: 356 executed, 110 rejected
    by the safety `capacity` check, 97 by compliance (inactive-line rule R3 was the cause in the one network checked).
    Rule violations were counted independently only for (s,S) (0 after the filter fix); the LP-type policies rely on the
    frozen gates and their executed orders were not re-checked. A recovery decision was executed in 23 of 60 cases.

No policy is selected: epsilon_W cannot be set. Not established: performance on held-out data. All configurations were
chosen on val.
