#!/bin/bash
# usage: run_seed.sh SEED   (train bundle for seed, then evaluate; seed 0 reuses the existing bundle)
cd "$(dirname "$0")/../../../.."
if [ "$1" != "0" ]; then SEED=$1 python -W ignore research/pharma_mas_forecasting/experiments/architectures/train_arch.py > logs/train_seed$1.log 2>&1 || exit 1; fi
SEED=$1 python -W ignore research/pharma_mas_forecasting/experiments/ablations/multiseed_eval.py > logs/eval_seed$1.log 2>&1
