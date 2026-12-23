#!/bin/bash
#SBATCH --job-name=ground
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ground-%x-%j.out
# Usage: sbatch --job-name=NAME run_ground_names.slurm <ground_names.py run args...>
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/ground-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
${PYTHON:-python} ground_names.py run "$@"
