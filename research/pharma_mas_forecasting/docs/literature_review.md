# Literature review (status: PARTIAL, search-snippet level only)

**Verification limits.** `arxiv.org` is not reachable from this sandbox (DNS failure), so the three anchor papers were
verified only through web-search result snippets, not by reading the full text. Nothing below about their experimental
details should be cited without reading the originals. Everything marked [UNVERIFIED] must be checked by a human.

## Anchor papers

| # | Paper | What the snippets confirm | Publication status | Task type | Relation to this study |
|---|---|---|---|---|---|
| 1 | Jannelli, Schoepf, Bickel, Netland, Brintrup. *Agentic LLMs in the Supply Chain: Towards Autonomous Multi-Agent Consensus-Seeking.* arXiv:2411.10184 (v1, 15 Nov 2024) | LLM agents negotiate consensus; inventory-management case study (bullwhip). | arXiv v1 confirmed. A library record lists the *International Journal of Production Research*, Dec 2025 [UNVERIFIED: not seen on the arXiv page]. | Inventory coordination, not forecasting. | Motivates agent consensus; does not address disruption forecasting. |
| 2 | AlMahri, Xu, Brintrup. *Automating Supply Chain Disruption Monitoring via an Agentic AI Approach.* arXiv:2601.09680 (14 Jan 2026) | Minimally supervised agentic framework monitoring multi-tier networks; a news-classification agent. A secondary summary reports F1≈0.99 for it [UNVERIFIED, secondary source]. | arXiv preprint; no journal version seen. | Monitoring/detection of disruptions from news. | Closest on agents + disruptions, but monitoring, not calibrated future-onset forecasting; no centralised-ML head-to-head confirmed. |
| 3 | Hao et al. *Detecting Early Warning Signals by Tracing Supply Chain Disruptions from Minimally Shared Information using a Multi-Agent Framework.* Search returned arXiv id "2611.41315" | Per-firm recurrence-network summaries of inventory series, warning, then upstream tracing; agent-based simulator. | **[UNVERIFIED]** The arXiv id could not be checked and looks unusual; treat the citation as unconfirmed until opened. | Early-warning *detection and localisation* of disruptions already under way. | Closest on partial information sharing; we differ by forecasting FUTURE onsets with calibrated probabilities and by comparing architectures. |

## Broader topics (to be completed; no claims made from memory)
Pharmaceutical shortage prediction, supply-chain resilience, multi-agent forecasting, digital twins, early-warning systems,
partial observability, probabilistic forecasting and calibration, graph-based supply-chain models. **Not yet reviewed in
this session** because no literature database is reachable. `paper/references.bib` therefore contains ONLY the three entries
above, flagged. No other reference may be added without checking it.

## Research gap (carefully worded)
Not "no one has done multi-agent supply-chain work". The gap we test: *a controlled, paired evaluation of whether
coordination among specialist agents improves calibrated FUTURE pharmaceutical supplier-disruption forecasts relative to
centralised ML, independent agents, simple late fusion and a single all-information agent, as information is removed,
delayed, noised or made contradictory.* This is evaluated on a synthetic benchmark only.
