#!/bin/bash
#SBATCH --job-name=qwen-grpo
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/qwen-grpo-%x-%j.out

# GRPO from the dev-selected real-SFT checkpoint (from curriculum, epoch 3).
# Usage: sbatch [--job-name=NAME] run_qwen3vl_2b_grpo.slurm OUTPUT_DIR [extra train args...]
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
mkdir -p logs logs/wandb
output_dir="$1"; shift
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/qwen-grpo-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp"
export MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels"
export PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels"
export WANDB_DIR="$(pwd)/logs/wandb"
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"

${PYTHON:-python} train_qwen3vl_2b_grpo.py \
  --sft-adapter outputs/qwen3vl_2b_real_sft_from_curriculum/dev_eval/epoch_3_adapter \
  --output-dir "$output_dir" \
  --wandb-run-name "${SLURM_JOB_NAME:-local}-${SLURM_JOB_ID:-$$}" \
  --snap-threshold 0.4 --temperature 0.7 --group 8 \
  --epochs 2 --images-per-step 4 --learning-rate 5e-6 --beta 0.04 \
  "$@"
