# Running and deploying the system

This page explains how to install and run everything, how to connect a real LLM, and what "deployable" means at the
current stage of the research.

## 1. What "deployable" means here (honest scope)

| Level | Meaning | Status |
|---|---|---|
| **Reproducible research software** | Anyone can install it, regenerate the data, run the tests and reproduce every result | ✅ Yes |
| **Runnable decision system on a simulated network** | The multi-agent system runs week by week on a supply network, makes plans, checks them and executes them in a simulator, with a full audit trail | ✅ Yes |
| **Pluggable LLM** | OpenAI, Anthropic or any OpenAI-compatible endpoint (e.g. Gemini) via environment variables; safe rule fallback if absent | ✅ Implemented; no LLM was invoked in the reported experiments (guard tested with a mock) |
| **Human-in-the-loop preparedness** | Recommendations → human accept / reject → completed / failed actions, tracked separately; only completed actions change the network | ⚠️ Implemented with simulated decision-makers only; weaker validation path than recovery (no signed authorisation); not production-ready |
| **Connected to real company data** | Live supplier feeds, ERP inventory, regulatory databases | ❌ Not yet. Needs data adapters and partner data (Phase 8) |
| **Validated for real operations** | Human approval workflow, monitoring, security review, validation with industry | ❌ Not yet (Phase 8) |

The architecture was designed so that the real-data step mainly replaces the **observation source** (today: the
simulator's `World.observe`) and the **execution target** (today: the simulator's decision log). The agents, safety
checks and audit trail stay the same.

```mermaid
flowchart LR
  subgraph NOW["Today (research)"]
    S1["Simulator observations"] --> AG1["Agents + safety"] --> X1["Simulator execution"]
  end
  subgraph LATER["Deployment path (future)"]
    S2["Supplier feeds, FDA/EMA alerts,<br/>ERP inventory, orders"] --> AG2["Same agents + safety"] --> H2["Human approval"] --> X2["ERP / procurement system"]
  end
  NOW -.replace adapters.-> LATER
```

## 2. Install

Python 3.11 or later.

```bash
git clone https://github.com/tarubee19/multi-agent-pharma-supply-chain-disruption.git
cd multi-agent-pharma-supply-chain-disruption
pip install -r requirements.txt
```

## 3. Regenerate the data

Data is not stored in git; it regenerates **deterministically** and is verified by content hashes.

```bash
# v2 dataset used by Phases 2–7 (3,600 scenarios) (~10 min on 2 CPU cores, 2.7 GB)
python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2
python mapsc/sim/verify.py check data_v2 mapsc/sim2/MANIFEST_v2_content.json

# v1 dataset (only for the v1 baseline study, ~4 min, ~2 GB)
python -m mapsc.sim.generate --out data --scale full --workers 8
```

Trained models needed by the final system are already in the repository:
`results/v2/models/selected/` (risk forecaster) and `results/v2/phase4/generator/` (scenario generator).

## 4. Run the tests

```bash
python -m pytest -q tests                    # all 137 tests (~3 min on 2 cores)
python -m pytest -q tests/test_v7r.py        # final two-workflow architecture (22 tests)
```

Some regression tests compare against the git tags of earlier phases (e.g. `v1-baseline`). They are skipped if the
repository has no git history, so clone with full history to run all of them.

## 5. Run the final system (Workflows A and B)

From a clean checkout, after `pip install -r requirements.txt` and regenerating `data_v2` (section 3):

```bash
python experiments/v7r_workflows.py && python experiments/v7r_workflows_report.py      # ~15 min, 2 cores
python experiments/v7r_gap.py --split val  --n 30 && python experiments/v7r_gap_report.py val
python experiments/v7r_gap.py --split test --n 30 && python experiments/v7r_gap_report.py test
python experiments/v7r_gap.py --split test --start 30 --n 30 --tag fresh && python experiments/v7r_gap_report.py test_fresh
# exploratory fusion experiment: needs the Phase 3 feature tables (built, not retrained) first
python experiments/v2_p3_build_tables.py && python experiments/v7r_fusion.py              # ~20 min
```

Results go to `results/v7r/` (`workflows/`, `gap/`, `fusion/`).

```python
from mapsc.agents_v2.config import V7RConfig
from mapsc.agents_v2.graph_v7r import V7RRunner

runner = V7RRunner(world, twin, tables, forecaster, duration_model,
                   cfg=V7RConfig(human_policy="high_risk"),   # none | high_risk | all  (simulated decision-maker)
                   network_index=i)
result = runner.run(t0=180)        # result["ledger"]: recommended / accepted / completed / failed / expired
```

`experiments/v7r_workflows.py` shows how `world`, `twin`, `tables` and the models are built for a test network.

A real human would replace the simulated policy by calling `PreparednessAgent.decide(...)` and completing actions
with their own input. Only completed, executable actions reach the network.

**Not production-ready:** preparedness actions pass only the preparedness gateway's own checks (accepted, line
active, site not held, stock level in [1, 3]). They are not protected by the full compliance / safety / signed
authorisation pathway that Workflow B recovery uses.

### Historical: first Phase 7 version (single-graph orchestration)

This development step of Phase 7 is preserved so its results stay reproducible:

```bash
python experiments/v2_p7_experiments.py   # B0, B1, B2, B3, B3f on 12 cases (~1 h on 2 cores)
python experiments/v2_p7_traces.py        # example decision traces → results/v2/phase7/traces.md
```

```python
from mapsc.agents_v2.config import OrchestrationConfig
from mapsc.agents_v2.llm_config import LLMClient
from mapsc.agents_v2.runner import MultiAgentRunner

runner = MultiAgentRunner(world, twin, tables, forecaster, generator, duration_model, kcap,
                          cfg=OrchestrationConfig(mode="hybrid"),   # "fixed", "dynamic" or "hybrid"
                          llm=LLMClient.from_env(), seed=0)
result = runner.run(t0=180)
```

Without an LLM configured, B3 uses the built-in **mock** LLM (tests the plumbing, not reasoning).

## 6. Connect a real LLM

**Keys are read only from environment variables. Never put a key in code, a notebook cell, a file or a commit.**

| Variable | Meaning | Example |
|---|---|---|
| `MAPSC_LLM_PROVIDER` | `openai`, `anthropic`, `mock` or `none` (default) | `openai` |
| `MAPSC_LLM_MODEL` | Model name | `gpt-4o-mini` |
| `MAPSC_LLM_API_KEY` | Your API key | (secret) |
| `MAPSC_LLM_BASE_URL` | Optional OpenAI-compatible endpoint | see Gemini below |
| `MAPSC_LLM_TIMEOUT`, `MAPSC_LLM_MAX_TOKENS` | Optional limits (defaults 20 s, 300 tokens) | `30`, `300` |
| `MAPSC_LLM_PRICE_IN`, `MAPSC_LLM_PRICE_OUT` | Optional USD per 1k tokens, for cost reporting | `0.00015`, `0.0006` |

**OpenAI**

```bash
export MAPSC_LLM_PROVIDER=openai
export MAPSC_LLM_MODEL=gpt-4o-mini
export MAPSC_LLM_API_KEY=<your key>
```

**Google Gemini** (through Google's OpenAI-compatible endpoint; not yet tested by us)

```bash
export MAPSC_LLM_PROVIDER=openai
export MAPSC_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export MAPSC_LLM_MODEL=gemini-2.0-flash
export MAPSC_LLM_API_KEY=<your Gemini key>
```

**Quick check that the key works**

```bash
python -c "from mapsc.agents_v2.llm_config import LLMClient; c=LLMClient.from_env(); print(c.complete('coordinator','route','Reply with JSON only.','{\"action\": \"end\"}')); print(c.usage())"
```

A JSON reply and a token count mean the key works.

In the final system the LLM is used only by the Risk Assessment agent, to rephrase report narratives. Pass it
explicitly: `V7RRunner(..., llm=LLMClient.from_env())`. Without `llm=`, reports are templates; this is how all reported
experiments ran. A rewrite that contains any number not present in the facts is rejected, and the template is kept.

## 7. Running in Google Colab (no local install)

1. Open a new notebook at colab.research.google.com.
2. Click the **key icon** (Secrets) in the left sidebar → *Add new secret* → name `LLM_KEY`, paste your key,
   enable *Notebook access*.
3. Run:

```python
!git clone https://github.com/tarubee19/multi-agent-pharma-supply-chain-disruption.git repo
%cd repo
!pip install -q -r requirements.txt
!python -m mapsc.sim2.generate_v2 --out data_v2 --scale full --workers 2

import os
from google.colab import userdata
os.environ["MAPSC_LLM_PROVIDER"] = "openai"
os.environ["MAPSC_LLM_BASE_URL"] = "https://generativelanguage.googleapis.com/v1beta/openai"  # remove for OpenAI
os.environ["MAPSC_LLM_MODEL"] = "gemini-2.0-flash"                                            # or gpt-4o-mini
os.environ["MAPSC_LLM_API_KEY"] = userdata.get("LLM_KEY")

!python -m pytest -q tests/test_v7r.py
```

4. To use the LLM in the final system, construct `V7RRunner(..., llm=LLMClient.from_env())` as in section 6. The
   historical Phase 7 LLM-coordination comparison runs with `!python experiments/v2_p7_experiments.py`.

## 8. Safety properties that carry over to deployment

* **No recovery plan executes without** passing deterministic compliance rules and a safety agent that issues a
  single-use, cryptographically signed authorisation bound to the exact plan, day and current state. Preparedness
  actions use a simpler gateway (see section 5).
* **The LLM cannot produce numbers or approve plans.** In the final system it may only rephrase report narratives; any
  failure or unsupported number falls back to the template.
* **As-of discipline**: agents only see information available on the decision date.
* **Full audit trail**: every decision is traceable to its evidence.
* **Weekly re-optimisation** from the newest observed state while a confirmed disruption is active.

For real use, a **human approval step** would also sit between the safety agent and the execution target of Workflow B
(Workflow A's preparedness actions are already human-decided). This is planned for the next phase.
