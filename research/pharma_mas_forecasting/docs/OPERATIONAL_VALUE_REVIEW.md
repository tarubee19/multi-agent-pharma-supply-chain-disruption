# What the operational-property experiments do and do not show (Phase 6, Task 3)

## Measured (G1; 5 training seeds unless stated; `results/final/p1..p4b_*_5seeds.csv`, `corruption_replication.csv`)
| Experiment | What was actually measured | Result | What it supports |
|---|---|---|---|
| P1 provenance | Share of alerts (rows alerted by all compared models) whose top feed, by one identical occlusion rule applied to each model's own score, matches an *author-defined* generator reference map | A .780, A_aug .781, D .782 (paired D-A_aug +.001) | Feed-level attribution is equally accurate for centralised and decomposed models when the same post-hoc occlusion is used. The reference map is an assumption, not ground truth about causes. |
| P2 deletion faithfulness | Does removing the top-attributed feed lower the score more than removing a random other feed? | top > random in ~99% for all models; effect 1.87-1.91 | Attributions are faithful to *model behaviour* for all architectures; none is more faithful. |
| P3 corroboration (D only) | Share of D alerts supported by >=2 feeds, and precision by corroboration level | 74% / 24% / 1.7% (>=2 / 1 / 0 feeds); precision .298 / .165 / .112 (inverse) | Corroboration count is NOT a reliability signal here. It cannot be offered as an operational confidence cue. Not computed for A, A_aug. |
| P4a flagged single-feed outage | Log-loss damage when a feed is flagged down | no difference between architectures | No isolation advantage under announced outages (all failure-trained models handle them). |
| P4b silent corruption (5 seeds x 2 draws x 40% network subsamples; shuffle, noise, stuck-at-median) | Log-loss damage when a feed is corrupted *without* a flag | D damage lower than A_aug by 0.00034 (CI excludes 0), than E_aug by 0.00017; better for 4 feeds, ~equal for network, worse for weather; all far below the practical margin | A small, feed-dependent robustness difference favouring D; practically negligible. The network CI excludes seed variance. |

## Not measured -- do not claim
Human auditability, analyst comprehension, time-to-decision, trust calibration, ability of a human to detect a wrong alert, cost-weighted decision quality, response lead time, privacy/data-ownership benefits (the specialists
run in one process on one table; no data was actually partitioned across organisations), latency or communication cost, maintainability. "Auditability" so far means only that D exposes per-feed specialist outputs and
coordination flags *natively*; the study shows that a centralised model gets equally accurate attributions by post-hoc occlusion (extra compute: six forward passes per alert), so even the *accuracy* of provenance is not an advantage of decomposition.
The words "auditability" and "organisational constraints" in the manuscript must therefore be framed as an untested hypothesis and design rationale, not as a finding.

## One small, measurable evaluation that would strengthen the argument (not run)
**Silent-feed fault localisation.** Inject a silent corruption into one randomly chosen feed on a random subset of networks (same mechanisms as P4b) and ask each architecture, *without being told which feed*, to name the corrupted feed
from information it can produce natively: D -> specialist-vs-coordinator disagreement / contradiction flags / specialist logit shift; A_aug/E_aug -> occlusion or feature-group permutation score shift. Metric: top-1 and top-2 localisation accuracy against the known injected feed,
plus extra compute per query. Why it is the right small test: it is a concrete operational task (finding the faulty data source) that decomposition could plausibly make cheaper or more accurate, it uses existing frozen bundles and only inference,
and it separates the structural claim (decomposition -> per-feed diagnostics) from the predictive claim already shown to be null. Cost: inference only, about 15-25 min per training seed on 4 cores for 6 feeds x 3 mechanisms x 2 draws on 40% subsamples (comparable to one corruption-replication seed); no retraining. Value if positive: first evidence for an operational (not predictive) benefit; if null, closes the auditability-by-design argument for this benchmark.
A human-subject auditability study would be a separate, larger project and is out of scope for a synthetic benchmark.

## Update (Phase 7): fault localisation was pre-specified and run
See `docs/PREREGISTRATION_FAULT_LOCALISATION.md`, manuscript 5.9b, `results/final/faultloc_accuracy.csv`, `faultloc_contrasts.csv`. Pooled top-1: D_native .612, E_aug_occl .514, D_occl .491, A_aug_occl .455, input_only .494. D_native beats both centralised occlusion diagnostics by >5 pp (Holm p=.001, bootstrap floor), driven by shuffle/stuck corruption; not for noise; the model-free check wins for noise/stuck but cannot see shuffles. Same-rule D_occl shows no advantage over E_aug. Human auditability remains unmeasured.

## Update 2 (Phase 8): fair native diagnostics
`docs/PREREGISTRATION_FAULT_LOCALISATION_2.md`; `results/final/faultloc2_*.csv|md`. Centralised group-TreeSHAP disagreement reaches .542 (A_aug) / .579 (E_aug) pooled top-1 vs D .612; the D advantage is +7.0 pp / +3.4 pp, concentrated in shuffles (+25-28 pp), reversed for noise (-10 to -12 pp), inconclusive for stuck values. D's own-drift ablation (.291) shows disagreement, not specialist outputs per se, is the active ingredient. Operational superiority is NOT supported; human auditability untested.
