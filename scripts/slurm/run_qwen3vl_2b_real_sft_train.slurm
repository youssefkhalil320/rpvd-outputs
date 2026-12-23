#!/bin/bash
#SBATCH --job-name=qwen-real-sft
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/qwen-real-sft-%x-%j.out

# Real-image SFT control on the v2 split (train 980 / dev 300). Every epoch the callback
# decodes dev, applies postprocess_predictions.py (snap 0.5) and logs dev pipeline F1.
# Usage:
#   sbatch --job-name=from-curr run_qwen3vl_2b_real_sft_train.slurm \
#     outputs/qwen3vl_2b_real_sft_from_curriculum outputs/qwen3vl_2b_20k_curriculum_lora/final_adapter
#   sbatch --job-name=from-base run_qwen3vl_2b_real_sft_train.slurm outputs/qwen3vl_2b_real_sft_from_base
# Extra arguments after the adapter (e.g. --limit-train 16 --epochs 1) are passed through.

set -euo pipefail

cd "${RPVD_ROOT:-$(pwd)}"
mkdir -p logs outputs logs/wandb

output_dir="$1"; shift
initial_adapter=()
if [[ $# -gt 0 && "$1" != --* ]]; then
  initial_adapter=(--initial-adapter "$1"); shift
fi

job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/qwen-real-sft-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp"
export MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels"
export PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels"
export WANDB_DIR="$(pwd)/logs/wandb"
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" \
  "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"

${PYTHON:-python} train_qwen3vl_2b_fulltext.py \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --real-split-file normalized_gold_v1/real_train_dev_test_split_v2.json \
  --real-snap-threshold 0.5 \
  --training-mode page \
  "${initial_adapter[@]}" \
  --output-dir "$output_dir" \
  --wandb-project prescriptions-qwen3vl-real-sft \
  --wandb-run-name "${SLURM_JOB_NAME:-local}-${SLURM_JOB_ID:-$$}" \
  --epochs 5 \
  --batch-size 1 \
  --gradient-accumulation 8 \
  --learning-rate 1e-5 \
  --logging-steps 10 \
  --resume auto \
  "$@"
