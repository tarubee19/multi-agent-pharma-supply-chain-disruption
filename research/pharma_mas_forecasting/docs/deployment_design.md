# Hospital-oriented deployment design (design only; nothing here is validated on real data)
Input adapters (one per source, each emitting timestamped `Record(source, entity, kind, value, event_time, publication_time,
observation_time, provenance)`): inventory, consumption, purchase orders, supplier records, lead times, delivery records,
regulatory notices, quality reports, logistics/port/weather feeds. The as-of rule (`observation_time <= decision time`) is enforced
at ingestion. Each specialist maps to a data owner (procurement = operations/logistics, pharmacy quality = quality,
finance = financial, regulatory affairs = regulatory), which is why the **availability** experiments (E7/E10) matter:
data owners may decline or fail to share. Outputs per supplier: calibrated probability per horizon, uncertainty
(reliability-bin interval), evidence list with source/time, contradictions, staleness, missing information, and *suggested
preparedness actions for human review only*. Audit trail: `explain_row` provenance record per forecast. Privacy: specialists can run
inside each data owner's boundary and share only (probability, staleness, missing share); raw records need not leave.
Not claimed: real-world readiness. Required before any pilot: real-data validation, drift monitoring, recalibration, human factors.
