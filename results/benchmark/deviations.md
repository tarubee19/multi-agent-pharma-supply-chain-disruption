## Departures from the specification

Recorded before the affected results were read (spec §18.2-18.5): reduced detection sets (val 0-19 selection, val
200-259 report), CROPS penalty floor raised from 0.5 to 2, PELT on the last 120 days, persistence in weeks, single
multi-head GRU.

Made afterwards:

* **Edge metrics for events with no downstream link** are now missing rather than zero. The scorer crashed on such an
  event while scoring MAPSC on the selection networks. The local-threshold summary had already been printed and seen;
  that method has no tuned parameter, and the change moved its edge recall from 0.53 to 0.56 and edge F1 from 0.30 to
  0.31. Detection rate and false alarms were unaffected.
* **26-week closed loop**: run in full (420 runs) in resumable chunks, after the owner asked for it. It supersedes the
  earlier 15-network gate check (`recovery_gate_rows.csv`).
* **Compliance filter of the (s,S) baseline fixed after its results were read.** It is our code, not a frozen gate: when
  every usable source of a product was held, it rescaled shares to 100 % and raised a held one (48 violations in 5 of 60
  cases). It now leaves that product unchanged. Only the 60 (s,S) runs were redone; total unmet moved from 109,963 to
  109,955 per case and violations to 0. The (s,S) settings were not retuned, so they were chosen with the old filter.
  The old rows are in `recovery_ss_superseded_rows.csv`.
* **Primary family** (owner decision, spec §18.7): the Hao comparisons were removed after their p-values had been seen,
  and the three recovery pairs were added before any closed-loop result existed.
* **Matched false-alarm table** (changed after the detection results were read). False alarms are counted as episodes,
  so a detector that alerts almost continuously has few episodes: at threshold 0.01 MAPSC "detects" 100 % of events.
  The table now uses only thresholds above the one with the most episodes. The selected thresholds, chosen before this,
  are not in that region. Read episode rates together with alert precision.
* **Forecasting report** (rewritten after an interrupted run): one horizon at a time, and per-model bootstrap
  intervals added. Same seed and draws; H7 and H14 point values match the interrupted run. Bootstrap p-values are now
  capped at 1.
* **Hao simulator and trigger, corrected after the first fidelity and val results were read.** The paper specifies
  replenishment (order what unfinished downstream orders still require) and make-to-order, whole-order fulfilment; we
  had used an order-up-to rule with part shipments. The paper-style run now also stays in localisation mode after the
  first upward changepoint. Unspecified settings were chosen before the rerun and not adjusted after it. The first
  result is kept in `hao_fidelity_superseded.json`. Val rows are unaffected (rerun: identical event by event).
* **Scikit-learn version.** The frozen Phase 3 models were saved with 1.9.1 and are loaded with 1.10.0, which warns
  that results may differ. Val AUPRC and log loss at all four horizons match a committed candidate in
  `results/v2/phase3_metrics.json`, so no effect was seen on val.
* **Spend-matched buffer control added** (owner request, spec §18.8) after the closed-loop results were read. Its two
  primary tests joined the Holm family, so the adjusted p-values of the other primary comparisons are larger than in
  earlier versions of this report. Calibration read spend only. The floor is written into the execution log by our code
  with the preparedness gate's only stock check (limit [1, 3]); Phase 7R is unchanged.
* **Earlier statement withdrawn:** the closed-loop table previously showed 0 rule violations for the LP-type policies.
  The frozen cycle never records that field, so those zeros were not measurements. The column now says "not measured".

