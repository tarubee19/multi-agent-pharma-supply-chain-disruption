# Literature verification status (Phase 7) — what is and is not verified

**Outcome: the original-source verification gap is NOT resolved.** In this phase one ordinary fetch of three arXiv abstract pages (2411.10184, 2601.09680, 2509.01813) failed for all three with `getaddrinfo ENOTFOUND arxiv.org` (host outside the session's allowed domains). No mirror or workaround was attempted, and no further host tests were made. Every bibliographic statement below therefore keeps the tier assigned in `docs/literature_review.md` (T1 = primary source read; T2 = multi-source bibliographic record; T3 = snippet). Only two items are T1 and both are GitHub READMEs, not papers.

## What the paper may and may not say
| Statement | Allowed? |
|---|---|
| Related work exists on LLM-agent supply-chain consensus, LLM-agent disruption monitoring, federated risk prediction, LLM-agent shortage simulation, ML drug-shortage prediction, modality/feature dropout | Yes, as 'reported in the cited records', without method or result detail |
| Specific numbers, datasets, baselines or limitations of any cited paper | No (not read) |
| 'To our knowledge no prior work ...' or any novelty claim | No |
| Claims that prior systems lack failure-aware centralised baselines | No (not read) |

## Taxonomy used to place work (by task, from titles/abstract snippets only; tier T2/T3)
| Task | Meaning | Items (tier) |
|---|---|---|
| Monitoring | Track current events/news and surface them; no forecast | AlMahri, Xu, Brintrup 2026 (T2) |
| Anomaly / early-warning detection | Detect that something is already wrong or trace it | Hao et al. 2026 (T3, id unverified) |
| Risk assessment | Score exposure or suitability, not time-to-event | MARS / AutoMARS (T3, not in bib) |
| Forecasting future disruption (this paper) | Calibrated P(new onset in (t,t+H]) from as-of information | ML drug-shortage prediction, Pall et al. 2023 (T2); federated order-delay risk prediction, Zheng et al. 2023 (T2, delay prediction rather than shortage onset) |
| Simulation | Simulate agents and shortage dynamics | ShortageSim (T2); ISOMORPH (T1 README only) |
| Control | Inventory decisions with multi-agent RL | Kotecha & del Rio Chanona 2024 (T2) |
| Missing-feature robustness | Train for test-time missingness | MIRRAMS 2025 (T3); modality-dropout studies (T3, not in bib) |

## Items that must stay flagged in the bibliography
`hao2026detecting` (authors and arXiv id unverified, remove from the intro's evidence role or cite as 'reported'); `zheng2025adaptive`, `mirrams2025`, `dienes2024pharma`, `blossey2021uncertainty` (T3: incomplete authors/venue). Journal status of `jannelli2024agentic` and `shortagesim2026` is from library/AAAI listings only.

## What the user can do to close the gap
Allow `arxiv.org`, `doi.org`, `api.crossref.org` (or supply PDFs of the ~12 bibliography entries). Then: read each primary source, record venue/year/authors/method/data/metrics/limitations, upgrade tiers, and only then consider a restrained positioning statement. Until then the contribution is stated as a controlled negative/conditional empirical result with no novelty claim.
