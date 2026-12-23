#!/bin/bash
#SBATCH --job-name=score-cands
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/score-cands-%x-%j.out
# Reader-likelihood scoring of slot candidates. Usage: sbatch run_score_candidates.slurm <score_candidates.py run args>
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/score-cands-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
${PYTHON:-python} score_candidates.py run "$@"
