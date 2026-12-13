# Known issues / limitations
1. arxiv.org unreachable: anchor papers unverified beyond search snippets; paper 3's arXiv id looks anomalous.
2. All data synthetic; hazard coefficients expert-set; no real-world claim possible.
3. `operations` specialist holds 80/150 columns (quality+operational signals), so "six agents" are unequal.
4. Earlier-phase `test`/OOD splits are not untouched; the holdout is.
5. Specialist and centralised models share one learner class; conclusions may differ for other learners.
6. No LLM experiment (no API access); no operational simulation (E13).
