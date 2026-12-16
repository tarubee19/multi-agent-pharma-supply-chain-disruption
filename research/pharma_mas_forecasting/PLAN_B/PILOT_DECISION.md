# PILOT_DECISION

**Recommendation: do NOT launch the full multi-seed confirmation of the architectural claim as designed. Revise first (or stop that claim).** Awaiting your decision.

Why:
1. The headline hypothesis ("individually optimised masking of specialists makes the multi-agent team more robust than comparable alternatives") is not supported in the pilot: individual selection beats a common masking level by ≤0.0003 log loss (below any practical margin used in Plan A), and the team loses to the matched centralised comparators (A_S_aug, E_S_aug) under within-feed degradation (+0.0011 to +0.0013) and overall (+0.0003 to +0.0005).
2. The part that does work (masking exposure helps specialists and teams under within-feed degradation: −0.007 to −0.009 vs clean) also works, and slightly better, for centralised models. It is a property of training-time exposure, not of the multi-agent decomposition.
3. Costs: small but consistent clean-data loss (+0.0002 to +0.0006) and no benefit in feed or compound outages.

What would still be informative (your choice, each needs approval): (a) a fresh-seed confirmation on `planb_confirm` of just the matched comparison "random_individual vs A_S_aug/E_S_aug vs common-level team" with 5 seeds and Holm-corrected, as a pre-registered negative/equivalence test (~8 h on this machine); (b) a different-failure-pattern test (masks not in the training family, silent corruption) to see whether specialist-level masking generalises better than centralised exposure; (c) stopping Plan B here and reporting it as a documented negative finding. The reliability-aware coordinator (Phase 4 of the brief) is not recommended until a specialist-level benefit over matched centralised models appears.

Not done / not opened: `planb_confirm`, `confirm2`, G1 test, `holdout_iid`; no full multi-seed run.

---
## Update after the pre-registered confirmation (`planb_confirm`, seeds 2–5)
The confirmation resolved to **outcome B** (see `CONFIRMATION_RESULTS.md`). Specialist-level masking improves the team under within-feed degradation (random_individual −.0082, fixed_individual −.0068 vs the clean team; beyond the practical margin δ=.00173), but the equally masking-trained centralised models `A_S_aug` (.15939) and `E_S_aug` (.15928) are slightly better than random_individual (.15993) and fixed_individual (.16056) overall; differences (+.0005 to +.0013) are within δ in the primary family and consistently signed across seeds. Individual vs common masking gains are ≤.0002 (negligible). Arm M is worse. The pilot's expectation (B) was confirmed; no multi-agent architectural advantage is claimed. Decision: do not continue to the reliability-aware coordinator on this hypothesis; any further step requires your approval.
