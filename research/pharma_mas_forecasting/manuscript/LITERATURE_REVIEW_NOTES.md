# Literature review notes (internal)

## Method and limits
Searches: WebSearch for topic keywords (supply-chain disruption prediction, pharmaceutical resilience, modality/sensor dropout, missingness shift, tabular missing data, multi-agent supply-chain systems). Verification via Crossref and arXiv APIs (web page fetch was unavailable). Not a systematic review.

Tiers (also in `references.bib` header): **V1** title/authors/venue/year/DOI matched in Crossref (abstract read where available); **V2** matched in the arXiv record (abstract read), venue not machine-verified; **V3** established reference, volume/pages not machine-verified.

## Tier flags needing manual check before submission
- V3 / venue not in Crossref: Srivastava 2014 (JMLR page numbers), Wager 2013 (NeurIPS), Le Morvan 2021 (NeurIPS), Ke 2017 (LightGBM, NeurIPS), Guo 2017 (ICML), Hendrycks 2019 (ICLR), Ovadia 2019 (NeurIPS), Stempfle 2025 (ICML), Ma 2021 (AAAI), Wolpert 1992, Jacobs 1991, Rubin 1976, Chen 2016 – check volume/pages/venue strings.
- Preprints (V2): Liu 2017, Mohta 2021, Abdelaziz 2020, Wu 2024, Çallı 2021, Rockenschaub 2024, Lee 2025, Turtel 2026, AlMahri 2026, Quan 2026, Hao 2026 – check whether a peer-reviewed version exists.
- Mena et al.: Crossref lists the book chapter as 2026 (ECML PKDD 2024 workshops volume), arXiv preprint 2024. The bib uses 2026 with the arXiv note.
- Baryannis (FGCS, IJPR) and Ivanov (IJPR): title-level claims checked via search snippets and Crossref metadata; abstracts not read in full. The paper's statements about them are limited to topic descriptions.
- arXiv IDs 2610.17206 and 2611.41315 look unusual; they were verified against the arXiv API (title and authors matched).

## Closest work and the gap
Closest: MIRRAMS (Lee 2025), Rockenschaub 2024, Stempfle 2025 (tabular missingness shift, training-time), Mena 2024 (sensor dropout, EO), Ducharme 2024 (missing downstream data, supply-chain demand, not disruption/not masking), AlMahri/Hao (LLM agents, partial information).
Gap statement (as in the paper): *within the searches conducted* we found no study combining supply-chain disruption forecasting, source-specific training-time masking, several held-out failure mechanisms, and matched centralised comparators. No "first" or "nobody has studied" claim is made.

## Novelty claims that remain uncertain
- Absence of prior supply-chain work on training-time masking: depends on search coverage; commercial/grey literature and non-English venues not searched.
- Whether Mena/Stempfle-type methods have been applied to logistics data in unindexed venues.
- Positioning relative to multi-agent LLM work is by abstract only.
