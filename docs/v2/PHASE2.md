# Phase 2 report: PharmaNet-Disrupt v2, a causally realistic dataset for proactive forecasting

**Status: all 10 acceptance criteria met (evidence in §6).** No forecasting model was trained. v1 code,
data and results are unchanged: the git diff against `v1-baseline` is empty, and all 184 v1 data files
match their recorded hashes.

**Reproduce (about 10 minutes on 2 CPU cores, 2.7 GB):**
```
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2
python mapsc/sim/verify.py check data_v2 mapsc/sim2/MANIFEST_v2_content.json    # content hashes, 257 files
python experiments/v2_p2_diagnostics.py                                          # results/v2, figures/v2
python -m pytest -q tests                                                        # 15 tests
```

## 1. Files

| File | Purpose |
|---|---|
| `mapsc/sim2/health.py` | latent supplier-health process; hazard-driven onsets; inspection, storm and port causal chains |
| `mapsc/sim2/signals.py` | timestamped numeric indicators and text alerts, decoys, missingness, duplicates |
| `mapsc/sim2/generate_v2.py` | builds the v2 dataset (reuses v1 sampler, physics and table builder **unchanged**) |
| `mapsc/sim2/asof.py` | as-of availability mechanism: `snapshot()`, `asof_series()`, `expanding_z()`, hidden-field filter |
| `mapsc/sim2/MANIFEST_v2_content.json` | content hashes of the v2 data |
| `tests/test_v2_generator.py` | 8 tests (timestamps, as-of perturbation, hidden fields, determinism, same network as v1) |
| `experiments/v2_p2_diagnostics.py` | the 10 diagnostics and the plots |
| `results/v2/phase2_diagnostics.json`, `figures/v2/p2_*.png` | outputs |

## 2. Generator design

**What is kept from v1.**
* Each v2 scenario has the **same network as v1** (same v1 seed): products, sites, API makers, links,
  buffers.
* v1's planned maintenance and demand surges are reused.
* The v1 physics (`pharmasim.simulate`) and the v1 table and label builder are reused unchanged.
* Only v1's *supply* events and v1's alerts are replaced.

**Hidden health state per node**, simulated daily over the 180-day burn-in plus 730 days:

| Factor | Dynamics |
|---|---|
| E equipment | OU process (τ = 120 d); improved by planned maintenance and after failures |
| Q quality system | OU process (τ = 60 d) plus deviation shocks (1.5 per year) that decay; most resolve |
| Lb labour | OU process (τ = 30 d) |
| F financial stress | per parent company: OU process (τ = 180 d) plus distress shocks; shared by sister sites |
| G regional trade / geopolitical risk | per region: OU process (τ = 240 d) |
| Cp capacity pressure | low headroom, plus demand surges in classes the site serves |
| U hidden factor | drives the hazard but appears in **no** signal, so some disruptions have no warning |

**Onsets are random draws from the hazard each day; nothing is scheduled first.**

| Type | Pathway |
|---|---|
| quality_failure (site) | λ ∝ exp(0.85Q + 0.45E + 0.25Lb + 0.25Cp + 0.3F + 0.65U) |
| api_shortage (API maker) | λ ∝ exp(0.7Q + 0.5F + 0.45G + 0.25E + 0.65U) |
| discontinuation (product line) | λ ∝ exp(1.1F + 0.5U); decided with 0–180 d notice |
| regulatory_action | inspection → findings ~ Poisson(exp(0.3 + 0.9Q)) → NAI / VAI / OAI → action with prob. ∝ σ(−1 + 0.8Q + 0.5U), 20–300 d later; plus unwarned actions |
| natural_disaster | storm threats with forecasts (lead 2–10 d, revised, P(hit) ~ Beta(2,4)); plus unforecast quakes and floods |
| logistics_disruption | port-congestion threats (lead 5–21 d, P(hit) ~ Beta(2,5)) hit each exposed site with its own delay and severity; plus unforecast lane failures |

* **Severity and duration** come from the v1 ranges, shifted by Q at onset. This gives a genuine
  signal for impact estimation in Phase 4.
* **Rate calibration (`RATE_CAL`):** mean counts per scenario are matched to the v1 catalogue. For
  example, quality failures are 1.59 per scenario in v2 vs 1.79 in v1, and regulatory actions 0.50
  vs 0.40. The calibration targets the v1 event mix, not any model metric.

## 3. Observation layer and timestamps

Each record has four timestamps:
* `event_time`: when the condition occurred, or for a forecast or notice, the date it refers to
* `publication_time`
* `ingestion_time`: feed latency, plus a 4% outage risk adding 10–40 days
* `observation_time`: at least `ingestion_time`

**Numeric indicators** (table `signals`, long format) for each supply node:

| Family | Indicators | Cadence and publication |
|---|---|---|
| Operational | OTIF, lead-time deviation, fulfilment variability (buyer-computed, published at week end); responsiveness, utilisation (supplier-reported, delayed) | weekly |
| Quality | batch rejection rate, deviations, open investigations, batch-release delay | monthly supplier report, published after a median 10 d; 10% missing for sites, 35% for API makers |
| Financial | credit-risk score (agency), payment-terms stress (buyer AP data) | monthly |
| External | regional trade-risk index | monthly |

**Text alerts** (table `alerts_v2`):
* **Leading:** Form 483 (published 15–90 d after inspection), warning letters (40–150 d, sometimes
  *after* the action starts), corrective-action notices, quality deviations, financial distress,
  discontinuation notices, planned-shutdown notices.
* **Forecasts:** storm and port forecasts with `forecast_prob`, revisions and cancellations.
* **Concurrent / lagging:** post-onset reports with source-specific delays that overlap across
  types, so the delay does not reveal the event type. Also causal allocation notices (fixing the v1
  look-ahead) and national shortage listings.
* **Decoys:** unverified rumours (2 per year), resolved investigations, "no action" inspection
  closures, cancelled forecasts.
* **Other realism:** 20% duplicated reposts (`duplicate_of`), and imperfect entity names
  (`entity_text` aliases, a target for the later LLM entity-resolution step).

**Other new tables:**
* `nodes_v2`: tier, region, parent company, port corridor
* `dependencies`: API→site, site→product, site→parent, site→corridor
* `node_health`: **hidden** ground truth (`true_*` latent factors and hazard)

**As-of mechanism (`asof.py`).**
* A record is usable on day *t* only if `observation_time ≤ t`.
* Values are a step function of the latest observed record, with the record's age kept.
* Normalisation uses only the node's own past (`expanding_z`) or train-split population constants,
  never the full 730-day series.
* `observable()` drops hidden columns: the `true_*` and `label_*` prefixes, plus `v2_pathway`,
  `decision_day` and `is_false_alarm`.
* `metadata.json` lists the hidden tables and columns.

## 4. Assumptions (all synthetic, stated for the paper)

1. **Hazard form.** Supplier health is a set of latent processes, and the onset hazard is log-linear
   in them. The coefficients are expert-set, not estimated from real data.
2. **Observable quality and financial data.** The buyer receives monthly quality KPIs from a supplier
   quality agreement and monthly credit scores. Many real buyers have only part of this.
3. **Operational KPIs are mostly concurrent.** Before onset they shift only slightly with equipment,
   labour and pressure; they move strongly once capacity falls.
4. **Regulatory timing.** FDA warning-letter publication lags inspections by months, so some letters
   appear after the action they foreshadow.
5. **Forecasts.** Storm and port forecasts have short leads and low hit rates (30% and 24% materialise).
6. **Shared risk** enters through region, port corridor and parent company. API-shortage impact
   reaches manufacturers through the v1 physics (API stocks), not as a separate site onset.
7. **Event rates** stay enriched, as in v1, so there are enough onsets to learn from.

## 5. Diagnostic results (test split unless stated)

**Signal behaviour before onset vs controls** (`p2_signal_trends_by_type.png`):
* **Quality failures and API shortages:** deviations, open investigations, release delay and rejection
  rate drift up over the 60 days before onset. The rejection rate jumps in the last ~10 days, reflecting
  the hidden v1 QC precursor.
* **Discontinuations:** credit-risk and payment stress rise from about 90 days out, and notices are
  observed months ahead.
* **Regulatory actions:** elevated deviations and investigations, and leading alerts in about 60–90%
  of cases.
* **Storms and ports:** the forecast probability rises 1–3 weeks before onset.
* **Concurrent only:** OTIF, lead time, fulfilment variability and utilisation move almost only
  *after* onset.

**Discrimination.**

| | H=7 | H=14 | H=30 | H=60 |
|---|---|---|---|---|
| base rate | 0.70% | 1.41% | 3.01% | 6.03% |
| untrained numeric composite, AUROC | 0.58 | 0.58 | 0.58 | 0.57 |
| + leading alerts and forecasts (fixed weights), AUROC | 0.67 | 0.65 | 0.63 | 0.61 |
| **oracle: true hidden hazard, AUROC (analysis only)** | 0.73 | 0.73 | 0.73 | 0.73 |

The signals are genuine but far from deterministic. Even perfect knowledge of the hidden health
reaches only 0.73, because onsets are stochastic. This oracle excludes the storm, port and notice
channels.

**Theoretically predictable share.** An onset counts as warnable if, by onset − H, a node-specific
leading alert was observed in the last 120 days, an open forecast had probability ≥ 0.3, or the
numeric composite was ≥ 1 SD.

| H | all | discontinuation | regulatory | logistics | quality | natural disaster | API |
|---|---|---|---|---|---|---|---|
| 7 | 44% | 82% | 67% | 59% | 39% | 39% | 22% |
| 30 | 37% | 76% | 62% | 35% | 37% | 25% | 20% |
| 60 | 36% | 68% | 56% | 36% | 36% | 27% | 20% |

* **Unwarnable at H=30:** 63% of onsets, so weak or absent warnings are common.
* **False positives of the same rule:** it also fires on 18% of negative node-days, so it is not a shortcut.

**False-positive warnings.** Share of each warning followed by an onset at that node within 120 days:

| Warning | Followed by onset |
|---|---|
| Form 483 | 21% |
| warning letter | 17% |
| corrective action | 17% |
| quality deviation | 14% |
| financial distress | 13% |

* **Forecasts:** 30% of storm forecasts and 24% of port forecasts materialise.
* **Rumours:** all 1,622 unverified reports are false.

**Delays.** Median publication delay after the event:

| Source | Median delay |
|---|---|
| news | 2 d |
| supplier notifications | 10 d |
| FDA recall notices | 19 d |
| Form 483 | 52 d |
| warning letters | 94 d |
| storm forecasts | 3 d before the event |
| port forecasts | 7 d before |
| discontinuation notices | 84 d before |

Ingestion takes a median of 1–3 days; 4% of alerts suffer an outage.

**Cross-supplier propagation:** share of a node's onsets followed by an onset at a related node within 30 days.

| Relation | Share | Note |
|---|---|---|
| same region | 20.7% | |
| same parent company | 12.4% | |
| API maker → customer site | 6.5% | the impact flows through physics, not a site onset |
| unrelated | 6.3% | |

Downstream link impairment after an API-shortage onset: median 1 day, 90th percentile 102 days.

**Unwarned pathways (test):**
* 34 of 213 regulatory actions
* 30 of 158 natural disasters
* 123 of 291 logistics disruptions
* the U-driven share of every health-driven quality failure and API shortage

**Missing data:**

| Data | Observed or missing |
|---|---|
| weekly operational rows | 95% observed (90% in ood_noise and ood_signal) |
| monthly quality rows | 81% observed |
| link-day data gaps | 2.2% |

**IID vs OOD (H=30).** `test_ood_signal` has 1.5× noise, 1.75× delays and 2× missingness.

| Split | Onsets per node | Base rate | Composite AUROC | + alerts | Oracle | Warnable |
|---|---|---|---|---|---|---|
| test | 0.64 | 3.0% | 0.578 | 0.628 | 0.729 | 37% |
| ood_severe | 1.06 | 5.4% | 0.590 | 0.620 | 0.733 | 36% |
| ood_network | 0.70 | 3.3% | 0.578 | 0.633 | – | 37% |
| ood_noise | 0.71 | 3.4% | 0.538 | 0.588 | – | 39% |
| ood_signal | 0.61 | 2.8% | 0.563 | 0.617 | 0.720 | 39% |

## 6. Acceptance criteria

| # | Criterion | Evidence |
|---|---|---|
| 1 | Genuine leading signals exist | pre-onset drift (plot); composite + alerts AUROC 0.63–0.67 against a 0.5 baseline |
| 2 | Not labels in disguise | oracle 0.73; warning → onset conversion 13–21%; rule fires on 18% of negatives |
| 3 | Weak or absent warnings | 63% unwarnable at H=30; the hidden factor U; unwarned pathways |
| 4 | False alarms and decoys | rumours, cancelled forecasts, resolved investigations, NAI closures, financial distress without shutdown |
| 5 | As-of availability | `test_snapshot_uses_only_observed_records` perturbs every future record and the snapshot is unchanged; timestamp-order tests |
| 6 | Hidden fields excluded | `observable()` filter; hidden-column tests; metadata lists hidden tables and columns |
| 7 | Shared disruptions plausible | same region 3.3× unrelated; parent 2×; per-site delay and severity for port events |
| 8 | Reproducible across seeds | determinism test; full `test_ood_signal` regenerated with 0 of 21 content mismatches; manifest of 257 files |
| 9 | v1 unchanged | `git diff v1-baseline` empty for v1 code and results; v1 data 184/184 hashes match |
| 10 | Report and plots saved | this file, `results/v2/phase2_diagnostics.json`, `figures/v2/p2_*.png` |

## 7. Remaining weaknesses

* **Synthetic by construction:** the hazard coefficients and signal loadings are expert-set.
  Realism needs the FDA/ASHP plausibility check (plan §11).
* **Operational KPIs carry almost no pre-onset information.** This is defensible, but a reviewer may
  argue delivery trends lead in practice. It could be a sensitivity variant, not a tuning target.
* **Control-curve selection effect:** controls mix site and API nodes, while some onset types (e.g.
  logistics) are site-only. Phase 3 should compare within tier.
* **No API-shortage onset at customer sites:** these show only as physical impact. Forecasting
  "site will be impacted by upstream" is a separate target, if wanted.
* **Oracle ceiling is partial:** the oracle covers only the health-hazard types; forecast and notice
  channels add predictability for disasters, logistics and discontinuation.
* **Ingestion-only delays:** the buyer's acting delay is 0–1 days with no business-day calendar.
