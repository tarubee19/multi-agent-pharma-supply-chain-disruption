#!/usr/bin/env bash
# Reproduce everything from scratch (about 1.5-2 h on a 2-core laptop; faster with more cores).
set -euo pipefail
cd "$(dirname "$0")"
pip install -r requirements.txt
# 1. dataset (PharmaNet-Disrupt, ~2 GB, deterministic) + content check
python -m mapsc.sim.generate --out data --scale full --workers "$(nproc)"
python mapsc/sim/verify.py check data mapsc/sim/MANIFEST_content.json
# 2. feature caches (observable signals only)
python -c "from mapsc.features import cache, build_train; [cache('data', s) for s in ['val','test','test_ood_severe','test_ood_network','test_ood_noise']]; build_train()"
# 3. experiments
python experiments/exp2_piml_diagnosis.py          # Stage 0 + Agent 2 : PIML diagnosis
python experiments/exp1_early_warning.py           # Agent 1          : early warning
python -c "import pickle; d=pickle.load(open('cache/test.pkl','rb')); d['link']['meta'][['scenario_id','link_id']].to_parquet('results/test_link_meta.parquet')"
python experiments/score_split.py val              # Early Warning risk on validation (for selection)
python experiments/train_diagnosis.py              # Agent 2 learned head (selection study)
SPLIT=val ONLY_SELECT=1 python experiments/exp345_decisions.py   # choose Agent 2 decision mode on VALIDATION
python experiments/exp345_decisions.py             # Agents 3-6 + orchestrator on TEST : decisions and ablation
python experiments/make_figures.py
python experiments/make_tables.py
# 4. demo: one disruption, full multi-agent system
python -m mapsc.cli --scenario test-00000 --event 0
