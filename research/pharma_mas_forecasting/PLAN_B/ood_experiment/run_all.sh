#!/bin/bash
# serial OOD scoring chain (4 cores: never run two LightGBM jobs at once)
cd "$(git rev-parse --show-toplevel)"; D=research/pharma_mas_forecasting/PLAN_B/ood_experiment; mkdir -p $D/logs
for s in "$@"; do
  [ -f $D/results/ood_scores_seed$s.joblib ] && { echo "skip seed $s" >> $D/logs/chain.log; continue; }
  SEEDS=$s python -W ignore $D/run_ood.py > $D/logs/run_ood_seed$s.log 2>&1 && echo "done ood_$s" >> $D/logs/chain.log || echo "fail ood_$s" >> $D/logs/chain.log
done
echo OODDONE >> $D/logs/chain.log
