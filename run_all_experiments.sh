#!/usr/bin/env bash

# Activate conda environment "steering"
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate steering
else
  echo "conda command not found; please ensure Conda is installed and available in PATH." >&2
  exit 1
fi

set -euo pipefail

# Basic configuration (can be overridden via environment variables)
DEVICE="${DEVICE:-cuda:0}"
STEPS="${STEPS:-50000}"
ACT_SIZE="${ACT_SIZE:-10}"
DICT_SIZE="${DICT_SIZE:-320}"  # 100 * 32
K="${K:-3}"
SEED="${SEED:-0}"
RUNS_ROOT="${RUNS_ROOT:-runs/toy_sae}"

# Sweep-specific configuration
SGD_LRS="${SGD_LRS:-1e-5 3e-5 1e-4 3e-4 1e-3 3e-3 1e-2}"
SGD_BATCH_SIZES="${SGD_BATCH_SIZES:-64 256 1024 4096 16384}"
OPTIMIZERS="${OPTIMIZERS:-sgd adam adamw rmsprop adagrad adamax}"

BATCH_SIZE_LR_SWEEP="${BATCH_SIZE_LR_SWEEP:-4096}"
SGD_LR_FOR_BATCH_SWEEP="${SGD_LR_FOR_BATCH_SWEEP:-1e-2}"
BATCH_SIZE_OPT_SWEEP="${BATCH_SIZE_OPT_SWEEP:-4096}"
OPT_SWEEP_LR="${OPT_SWEEP_LR:-1e-3}"

PYTHON_BIN="${PYTHON_BIN:-python}"

echo "Running all SAE BatchTopK experiments..."
echo "Device: $DEVICE, Steps: $STEPS, Act size: $ACT_SIZE, Dict size: $DICT_SIZE, k: $K, Seed: $SEED"
echo "Runs root: $RUNS_ROOT"

# #############################################
# # 1) SGD learning-rate sweep
# #############################################

# echo
# echo "=== 1) SGD learning-rate sweep ==="

# $PYTHON_BIN run_sgd_lr_sweep.py \
#   --device "$DEVICE" \
#   --steps "$STEPS" \
#   --batch-size "$BATCH_SIZE_LR_SWEEP" \
#   --act-size "$ACT_SIZE" \
#   --dict-size "$DICT_SIZE" \
#   --k "$K" \
#   --seed "$SEED" \
#   --runs-root "$RUNS_ROOT" \
#   --run-alignment-plots \
#   --lrs $SGD_LRS

#############################################
# 2) SGD batch-size sweep
#############################################

echo
echo "=== 2) SGD batch-size sweep ==="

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

# #############################################
# # 3) Optimizer comparison sweep
# #############################################

# echo
# echo "=== 3) Optimizer comparison sweep ==="

# $PYTHON_BIN run_optimizer_sweep.py \
#   --device "$DEVICE" \
#   --steps "$STEPS" \
#   --batch-size "$BATCH_SIZE_OPT_SWEEP" \
#   --act-size "$ACT_SIZE" \
#   --dict-size "$DICT_SIZE" \
#   --k "$K" \
#   --lr "$OPT_SWEEP_LR" \
#   --seed "$SEED" \
#   --runs-root "$RUNS_ROOT" \
#   --run-alignment-plots \
#   --optimizers $OPTIMIZERS

# #############################################
# # 4) Summary plots for all sweeps
# #############################################

# echo
# echo "=== 4) Generating summary sweep plots ==="

# $PYTHON_BIN plot_sae_sweeps.py \
#   --runs-root "$RUNS_ROOT"

# echo
# echo "All experiments and plots completed."


