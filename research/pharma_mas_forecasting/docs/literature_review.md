# Literature review (expanded, 2026-12-13) — READ THE VERIFICATION LIMITS FIRST

## Verification limits (a blocker, not a detail)
From this sandbox only `github.com` is reachable. arXiv (all mirrors), doi.org, Crossref, OpenAlex, Semantic Scholar, Europe PMC, PMC, Springer, T&F,
AAAI, Zenodo, OpenReview and ResearchGate were all refused by the network policy; we did not try to circumvent it. Consequently **no paper below could be read in full
from its original**. Evidence tiers used in every row:
* **T1** primary source read (here: two GitHub READMEs only).
* **T2** bibliographic record seen in several independent search results (publisher/repository/aggregator metadata: venue, volume, pages or DOI) plus a content summary — metadata trusted, methodology/results NOT verified.
* **T3** one or two search snippets / abstract fragments only — existence plausible, nothing else verified.
All "methodology / datasets / baselines / metrics / limitations" statements below are what the snippets and abstracts said; they are not our reading of the papers.
**This review therefore does not meet the requested standard (original-paper verification). The minimum fix is to allow `arxiv.org`, `doi.org` (+ publisher redirects) and `api.crossref.org` for the session.**
Some arXiv identifiers returned by search look unusual (e.g. 2611.xxxxx, 2610.xxxxx); they are listed as returned and are unverified.

## Anchor papers (from the brief)
| Paper | Tier | What we can say | Doesn't |
|---|---|---|---|
| Jannelli et al., *Agentic LLMs in the Supply Chain: Towards Autonomous Multi-Agent Consensus-Seeking*, arXiv:2411.10184 (Nov 2024). A library record lists IJPR, Dec 2025. | T2 (arXiv) / T3 (journal) | LLM agents negotiate consensus; inventory case study; bullwhip reduction reported by a later paper | not forecasting; journal version unconfirmed |
| AlMahri, Xu, Brintrup, *Automating Supply Chain Disruption Monitoring via an Agentic AI Approach*, arXiv:2601.09680 (Jan 2026) | T2 | minimally supervised LLM agent framework for multi-tier monitoring; agents: disruption monitoring, knowledge-graph query, risk manager, CSCO; a secondary summary reports F1≈0.99 for news classification | monitoring/classification of news, not calibrated future-onset forecasting; no centralised-ML comparison seen |
| Hao et al., *Detecting Early Warning Signals … from Minimally Shared Information using a Multi-Agent Framework*, id returned as arXiv:2611.41315 | T3 (id unverified) | per-firm recurrence-network summaries of inventory series; warning then upstream tracing; DAG formulation balancing detection delay, localisation, privacy; agent-based simulator; beats a local inventory-threshold baseline | detection/localisation of disruptions under way, not forecasting future onsets |

## Additional papers by topic (2022–2026 unless noted)
**1 Multi-agent supply-chain intelligence**
| Work | Tier | Note |
|---|---|---|
| MARS: LLM-enhanced multi-agent supply-chain risk assessment, *Int. J. Production Research* (DOI fragment 10.1080/00207543.2026.2619562 from URL) and follow-up AutoMARS (arXiv id returned 2610.17206) | T3 | three specialised agents orchestrated with LangGraph; site-selection demonstration; LLM semantic reasoning |
| *From Topology to Trajectory: LLM-Driven World Models For Supply Chain Resilience* (arXiv id returned 2604.11041) | T3 | not examined |
| T-MARL: Transformer + multi-agent RL for supply-chain resilience (EAI) | T3 | nodes as agents; transformer over risk-precursor sequences predicts disruption probabilities; RL-based |
| AI Supply Chain Disruption Predictor (Zenodo 19579449) | T3 | agentic system via MCP; a Random Forest with 91.9% accuracy but ROC-AUC 0.576 — headline accuracy hides weak ranking; not peer reviewed |
| Kotecha & del Rio Chanona, GNN + MARL for inventory control (arXiv 2410.18631) | T2 | centralised training / decentralised execution (CTDE); inventory control, not forecasting |
**2 Pharmaceutical disruption / shortage prediction**
| Work | Tier | Note |
|---|---|---|
| Pall, Gauthier et al., *Predicting drug shortages using pharmacy data and machine learning*, Health Care Management Science (2023), PMC10009839 | T2 | 22 Canadian pharmacies + Health Canada shortage reports; features incl. days of supply and prior shortages; authors note pharmacies lack supplier-side visibility (a partial-observability motivation) |
| *Explainable ML for drug shortage prediction in a pandemic setting* (Springer chapter 10.1007/978-3-031-25599-1_11) | T3 | backorder classification at a distributor, explainability |
| ShortageSim: Cui, Jiang, Zhou, Qian, Zhang, Wang; AAAI 2026, DOI 10.1609/aaai.v40i45.41172; arXiv 2509.01813 | T2 | LLM agents (FDA, manufacturers, buyers) under information asymmetry; 2,925 FDA shortage events; reports up to 84% lower resolution lag for production-disruption cases vs a zero-shot baseline; a *policy simulation*, not an out-of-sample forecasting-accuracy comparison |
| ML in hospital pharmacy for shortage prediction (RJPT, 2025) | T3 | review-like; fragmented text |
| Systematic review of AI/ML in pharmaceutical supply-chain resilience (32 studies) | T3 | undated in results |
**3 Early-warning systems / disruption prediction with ML**
| Work | Tier | Note |
|---|---|---|
| Zheng, Kong, Brintrup, *Federated machine learning for privacy preserving, collective supply chain risk prediction*, IJPR 61(23):8115–8132 (2023), DOI 10.1080/00207543.2022.2164628 | T2 | federated learning across buyers to predict order delays; helps buyers with limited data; collective sharing not always best for buyers with large order books — direct precedent for "distributed information vs pooling" |
| Zheng, Ivanov, Brintrup, *An adaptive federated learning system for information sharing in supply chains*, IJPR 63(11):3938–3960 (2025) | T3 | follow-up |
| AI in supply-chain risk assessment: systematic review & bibliometrics (arXiv 2401.10895) | T3 | overview |
| *What if? Causal ML in supply chain risk management* (arXiv 2408.13556) | T3 | not examined |
| AI-driven early warning for semiconductor supply chains (Annals of Applied Sciences, 2024) | T3 | claims 94.3% accuracy, 15.3-day lead; self-reported; journal standing unverified |
**4–6 Partial observability, missing-data robustness, agents vs centralised learning**
| Work | Tier | Note |
|---|---|---|
| MIRRAMS (arXiv 2507.08280): robust tabular models under unseen missingness shifts | T3 | random masking during training for test-time missingness robustness (deep tabular) — same mechanism as our failure-aware training |
| IJCAI 2025 *Fully test-time adaptation for feature decrement in tabular data* | T3 | reports imputation methods suboptimal under test-time feature loss |
| Missing-modality learning survey (arXiv 2409.07825) and modality-dropout studies (MICCAI 2024; ICU transformer paper arXiv 2511.15847; "Conformal fusion under missing modalities" id 2608.07183) | T3 | modality dropout helps but does not fully close the gap vs dedicated models; late-fusion stackers over per-modality specialists kept AUC but lost AUPRC when a modality was absent (ICU study, as quoted) |
| Federated / distributed learning (Zheng et al. above); CTDE (Kotecha & del Rio Chanona) | T2 | the established "centralised vs distributed" framings in supply-chain ML |
**7 Synthetic benchmarks and digital twins**
| Work | Tier | Note |
|---|---|---|
| ISOMORPH: supply-chain digital twin, dataset generation, forecasting benchmarks (arXiv 2605.12768; authors per README: Zhang, Gu, Zhang, Elenius, Tyrrell, Bourdais, Owhadi, Katsoulakis, Sahai) | **T1 (fork README)** | multi-echelon simulator, T=7,300 days, 27 scenario rollouts, zero-shot foundation-model baselines (Chronos, Moirai, TimesFM, Lag-Llama), MAE/RMSE/MASE; targets demand/logistics forecasting, not disruption-onset forecasting |
| SCDisrupt-Synth (DOI 10.5281/zenodo.22073886) | **T1 (README)** | 2,400 source-level records, 600 prediction windows, 4 source types (news, social, supplier comms, financial), 12 sectors; **tiny** relative to PharmaNet-Disrupt; README states no baselines/metrics/limitations |
| SynDelay (arXiv 2509.05325), SupplyTwin (GitHub), cognitive digital supply-chain twin (arXiv 2309.14557) | T3 | delivery-delay dataset; disruption simulator; hybrid deep learning detection |
**8 Resilience / shortage reviews**
Dienes, Qorri & Felföldi (2024), *Pharma supply chain resilience: a systematic review*, Applied Studies in Agribusiness and Commerce — T3. Blossey, Hahn & Koberstein (2021), *Managing uncertainty in pharmaceutical supply chains: a structured review* (pre-2022; quantitative PSC models for drug shortages) — T3. Papalexi & Vafadarnikjoo (2025), Industry 4.0 and resilient capabilities in pharma supply chains, *Supply Chain Management: An Int. J.* — T3. Jaberidoost et al. (2013) pharmaceutical supply-chain risks — T3 (old).

## Is the research question novel? (honest assessment under the verification limits)
* **Closest neighbours:** Hao et al. (distributed early warning under minimal sharing — detection, not forecasting), ShortageSim (agents under information asymmetry — policy simulation), Zheng et al. (federated risk prediction under data-sharing constraints — pooled-vs-distributed learning, tabular ML), AlMahri et al. (agentic monitoring from news), Pall et al. (pharmacy-level shortage ML).
* **What we did not find in the (limited, snippet-level) search:** a controlled equal-information comparison of *specialist-agent decomposition with coordination features* against *centralised ML and against a failure-aware centralised control* for calibrated *future* pharmaceutical supplier-disruption forecasting. We therefore describe the question as "not found in a limited search", **not as established novel**. A proper novelty claim requires the full-text review above.
* **Is the negative finding a defensible contribution?** Yes, but modest and conditional: (i) it is a *controlled null* — equal information, paired network-level statistics, fresh holdout — against a literature in which agentic frameworks are mostly demonstrated without centralised baselines or reported with headline accuracy (cf. the ROC-AUC 0.576 example); (ii) the *failure-aware-training control* is a methodological point that the missing-modality literature already supports (T3), so we should present it as confirming known behaviour in a new domain, not as a discovery; (iii) it holds only for one synthetic generator and one learner family. The strongest publishable framing is the **conditions under which agent decomposition does or does not help forecasting** (see manuscript §Reframing), with the organisational benefits (data ownership, privacy, graceful degradation) as hypotheses for real deployments.
* Risk to novelty: Zheng et al.'s federated-vs-pooled line may already contain equivalent "distributed vs centralised" findings for supply-chain risk prediction; this must be checked against the full text.

---
## Phase 4 update — verification attempt and conceptual framework

### 4.1 Verification status (Task 5)
A second attempt to read the anchor papers from original sources was made in Phase 4 through the session's web tools (first anchor: arXiv 2509.01813, ShortageSim). It failed again: `getaddrinfo ENOTFOUND arxiv.org` — the host is outside the session's allowed network domains. As in Phases 1–2, no mirror or proxy workaround was attempted (the environment instructs not to probe hosts). **Original-source verification therefore remains NOT completed**, and the following are explicitly unmet: DOI resolution, publication status, methodology/dataset/baseline/metric extraction, and expansion beyond what had been read as primary text earlier (the two GitHub READMEs, T1) or recorded bibliographically (T2/T3).

| Anchor | What is known (tier) | Not verified |
|---|---|---|
| Zheng, Kong, Brintrup (2023) IJPR 61(23):8115–8132, DOI 10.1080/00207543.2022.2164628 — federated collective risk prediction | bibliographic record (T2) | method details, datasets, metrics, baselines, whether partial feed failure was studied |
| ShortageSim (AAAI 2026, DOI 10.1609/aaai.v40i45.41172; arXiv 2509.01813) — LLM-agent simulation of drug-shortage policy | bibliographic record (T2) | whether it forecasts onsets or simulates policy responses; evaluation protocol |
| SCDisrupt-Synth / ISOMORPH (GitHub READMEs, T1) | README claims: small synthetic records / generator descriptions | peer-review status, benchmark comparability |
Minimum access needed to finish the task: `arxiv.org`, `doi.org`, `api.crossref.org` (and publisher hosts for Zheng et al. and the AAAI proceedings). Until then, **no novelty claim is made** and the related-work text must be read as a research-design framing, not a survey.

### 4.2 Conceptual distinctions used in the paper (definitions, not literature claims)
* **Monitoring** — continuously collecting and displaying signals about suppliers (dashboards, alerts); no prediction target.
* **Detection** — deciding from current/past data that a disruption *has already begun* (target at time t is the current state; lead time ≤ 0). Detection systems are evaluated by detection delay and false alarms.
* **Risk assessment** — static or slowly varying scoring of suppliers/networks (e.g., vulnerability or criticality indices); typically no horizon-specific probability and no as-of evaluation.
* **Future disruption forecasting** (this study) — estimating, from information observable at t, the probability that a *new* disruption onset occurs in (t, t+H] for H = 7–60 days, evaluated by proper scoring rules (log loss, Brier), discrimination and calibrated alert budgets with explicit exclusion of already-disrupted nodes and right-censoring.
Practical consequence: studies that label *current* disruptions or use post-onset signals evaluate detection and cannot be compared with onset forecasts without re-labelling; our leakage audit (as-of invariance, no post-onset features, held-out generator lineage) is what keeps the forecasting target distinct.

### 4.3 What would settle novelty
(1) A search over multi-agent / federated / distributed supply-chain risk prediction restricted to *future onset forecasting under partial feed availability*; (2) a check whether any work compares decomposed systems with *failure-aware centralised* models (the matched control we emphasise); (3) the missing-modality robustness literature (T3 in this file) for the training-time-augmentation mechanism. Items (1)–(3) require the blocked hosts.
