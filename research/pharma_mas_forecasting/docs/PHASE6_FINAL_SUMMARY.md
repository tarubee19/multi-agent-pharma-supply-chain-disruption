# Phase 6 final summary (evidence strengthening; synthetic benchmark only)

## Fair GRU (3 seeds, common held-out-network stopping rule, hidden {48,96})
H30 log loss at 100/75/50/25%: A .1242/.1264/.1288/.1315; A_aug .1247/.1267/.1289/.1317; E_aug .1241/.1260/.1283/.1312; D .1241/.1260/.1278/.1306; F .1244/.1262/.1281/.1309.
Holm over 32: D-A_aug 15/16 'superior [practically negligible]', 1 equivalent; D-E_aug 2/16 superior-negligible, 14 equivalent; none practically meaningful (max |diff| .0018).
Limits: untuned beyond epochs/hidden size, reused G1 test split, 3 seeds, A_aug slightly worse than A. Not evidence of practical multi-agent value.

## Claims safe for the abstract
- Against clean-trained comparators D wins under missing feeds, but failure-trained centralised/single-agent models recover the same gain (G1, G2).
- Against matched failure-trained comparators no practically meaningful difference (G1 5 seeds, G2 3 seeds, fresh G2 split, fair GRU); G1 equivalence is retrospective, the fresh-split G2 result matched pre-registered expectations (30/32 equivalent, 0 superior).
- Operational-property experiments (occlusion, deletion, corroboration, isolation) show no difference in A vs D except D-only corroboration; no human auditability measured.
- Frozen G1 models do not transfer to G2 (distribution shift).

## Claims to weaken or remove
- Any "multi-agent superiority" (original GRU result removed as confounded; fair GRU is negligible).
- "Equivalence" for G1 as confirmatory (margin chosen after seeing results).
- Auditability / operational benefit (not measured), per-type findings (exploratory, mixed sign), cross-model-family generalisation beyond GBM and GRU, any real-world or hospital claim, novelty.

## Remaining limitations / future work
Real data; fresh G1 confirmation split; silent-feed fault-localisation evaluation (specified, not run); tuned/learned agents; literature verification (hosts blocked); E6 not started.

## Submission readiness
Ready as a careful negative/null-result benchmark paper on synthetic data after literature verification. Not ready for any claim of multi-agent superiority or deployment. Optional strengthening: fresh G1 split, fault-localisation evaluation.
