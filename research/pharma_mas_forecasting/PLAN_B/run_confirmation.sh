#!/bin/bash
# Plan B confirmation pipeline (frozen; see PLAN_B/CONFIRMATION_PROTOCOL.md). One seed at a time; serial (4 cores). Usage: PLAN_B/run_confirmation.sh 2 3 4 5
cd "$(git rev-parse --show-toplevel)"; PKG=research/pharma_mas_forecasting; mkdir -p logs
run() { name=$1; shift; env "$@" > logs/q_$name.log 2>&1 && echo "done $name" >> logs/queue.log || { echo "fail $name" >> logs/queue.log; return 1; }; }
for s in "$@"; do
  [ -f $PKG/data/cache/g2_arch_bundle$([ $s != 0 ] && echo _seed$s).joblib ] || run pbc_arch_$s GEN=g2 SEED=$s python -W ignore $PKG/experiments/architectures/train_arch.py || continue
  [ -f $PKG/data/cache/g2_e_aug_seed$s.joblib ] || run pbc_eaug_$s GEN=g2 SEED=$s python -W ignore $PKG/experiments/architectures/train_e_aug.py || continue
  run pbc_cands_$s SEED=$s NEEDED=1 python -W ignore $PKG/PLAN_B/training/train_candidates.py || continue
  run pbc_central_$s SEED=$s python -W ignore $PKG/PLAN_B/baselines/central_s.py || continue
  run pbc_score_$s SEEDS=$s PHASE=confirm python -W ignore $PKG/PLAN_B/coordination/team_compare.py
done
echo PBCDONE >> logs/queue.log
