#!/usr/bin/env bash

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate steering
fi

set -euo pipefail

DEVICE="${DEVICE:-cuda:0}"
STEPS="${STEPS:-50000}"
ACT_SIZE="${ACT_SIZE:-10}"
DICT_SIZE="${DICT_SIZE:-320}"  # 100 * 32
K="${K:-3}"
SEED="${SEED:-0}"
RUNS_ROOT="${RUNS_ROOT:-runs/toy_sae}"


SGD_LRS="${SGD_LRS:-1e-4 3e-4 1e-3 3e-3 1e-2 3e-2 1e-1 3e-1 1e-0 3e-0 10 30 100}"
BATCH_SIZE_LR_SWEEP="${BATCH_SIZE_LR_SWEEP:-4096}"
ADAPTIVE_LR="${ADAPTIVE_LR:-3e-1}"


SGD_LR_FOR_BATCH_SWEEP="${SGD_LR_FOR_BATCH_SWEEP:-3e-2}"
SGD_BATCH_SIZES="${SGD_BATCH_SIZES:-2 8 32 128 512 2048 8192}"


BATCH_SIZE_OPT_SWEEP="${BATCH_SIZE_OPT_SWEEP:-4096}"
OPT_SWEEP_LR="${OPT_SWEEP_LR:-3e-2}"
OPTIMIZERS="${OPTIMIZERS:-sgd adam adamw rmsprop adagrad adamax}"

PYTHON_BIN="${PYTHON_BIN:-python}"

$PYTHON_BIN run_sgd_lr_sweep.py \
  --device "$DEVICE" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE_LR_SWEEP" \
  --act-size "$ACT_SIZE" \
  --dict-size "$DICT_SIZE" \
  --k "$K" \
  --seed "$SEED" \
  --runs-root "$RUNS_ROOT" \
  --run-alignment-plots \
  --lrs $SGD_LRS

ADAPTIVE_RUN_DIR="${RUNS_ROOT}/batch_topk_sgd_adaptive/seed_${SEED}/sqrt_lr_${ADAPTIVE_LR}_bs_${BATCH_SIZE_LR_SWEEP}_k_${K}"
mkdir -p "$ADAPTIVE_RUN_DIR"

# Reuse the same shared GT dictionary & feature probabilities as the sweeps
SHARED_DIR="${RUNS_ROOT}/shared/seed_${SEED}"
GT_PATH="${SHARED_DIR}/gt_dictionary_act${ACT_SIZE}_dict${DICT_SIZE}.pt"
PROBS_PATH="${SHARED_DIR}/feature_probs_act${ACT_SIZE}_dict${DICT_SIZE}.pt"

$PYTHON_BIN -m train_batch_topk \
  --device "$DEVICE" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE_LR_SWEEP" \
  --act-size "$ACT_SIZE" \
  --dict-size "$DICT_SIZE" \
  --k "$K" \
  --lr "$ADAPTIVE_LR" \
  --lr-schedule "sqrt" \
  --seed "$SEED" \
  --gt-path "$GT_PATH" \
  --probs-path "$PROBS_PATH" \
  --run-dir "$ADAPTIVE_RUN_DIR"

ADAPTIVE_RUN_DIR_INV="${RUNS_ROOT}/batch_topk_sgd_adaptive/seed_${SEED}/inv_lr_${ADAPTIVE_LR}_bs_${BATCH_SIZE_LR_SWEEP}_k_${K}"
mkdir -p "$ADAPTIVE_RUN_DIR_INV"

$PYTHON_BIN -m train_batch_topk \
  --device "$DEVICE" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE_LR_SWEEP" \
  --act-size "$ACT_SIZE" \
  --dict-size "$DICT_SIZE" \
  --k "$K" \
  --lr "$ADAPTIVE_LR" \
  --lr-schedule "inv" \
  --seed "$SEED" \
  --gt-path "$GT_PATH" \
  --probs-path "$PROBS_PATH" \
  --run-dir "$ADAPTIVE_RUN_DIR_INV"

$PYTHON_BIN run_sgd_batch_sweep.py \
  --device "$DEVICE" \
  --steps "$STEPS" \
  --act-size "$ACT_SIZE" \
  --dict-size "$DICT_SIZE" \
  --k "$K" \
  --lr "$SGD_LR_FOR_BATCH_SWEEP" \
  --seed "$SEED" \
  --runs-root "$RUNS_ROOT" \
  --run-alignment-plots \
  --batch-sizes $SGD_BATCH_SIZES

$PYTHON_BIN run_optimizer_sweep.py \
  --device "$DEVICE" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE_OPT_SWEEP" \
  --act-size "$ACT_SIZE" \
  --dict-size "$DICT_SIZE" \
  --k "$K" \
  --lr "$OPT_SWEEP_LR" \
  --seed "$SEED" \
  --runs-root "$RUNS_ROOT" \
  --run-alignment-plots \
  --optimizers $OPTIMIZERS


$PYTHON_BIN plot_sae_sweeps.py \
  --runs-root "$RUNS_ROOT"


