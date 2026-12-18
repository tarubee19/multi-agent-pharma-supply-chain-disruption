# Paper integration (short)

**Where it fits:** a robustness section after the Plan B confirmation: "Does masking transfer to degradations unlike the training masks?"

**Defensible claims**
* On synthetic G2 data, training-time unit masking improved log loss (≈0.006 at q40, 0.010 at q60; 4/4 seeds, AUROC +0.03–0.04) and calibration under correlated feature-group failure that differs in structure and extent from training masks. Benefit exceeds the retrospective margin 0.00173 at all severities, and the G2-derived margin 0.0057 only at the highest severity.
* No benefit (differences ≤0.0003, slight harm) for stale snapshots, optimistic bias or reading noise: masking is robustness to *absence*, not to *wrong/old values*.
* A matched centralised model with the same masking was equal or slightly better than the multi-agent team in all mechanisms (equivalent within both margins); decomposition gave no advantage.
* Training-time masking does not repair calibration under value-based degradation for any model family.

**Unsupported claims**
* Multi-agent superiority or robustness advantage; general robustness to unseen disruptions; real supply-chain, hospital or clinical validity; that 0.00173 is a preregistered or validated threshold.

**Reporting rules:** state both margins and the dependence of the correlated-failure verdict on them; report per-seed signs; describe mechanisms as feature-level simulations; note A is missingness-type.

**Next step:** no further experiment is needed for the Plan B question. Proceed to the literature review and manuscript. Only if a reviewer asks: a real-data or alternative-generator check, outside this study's scope.
