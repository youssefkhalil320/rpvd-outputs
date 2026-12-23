#!/bin/bash
#SBATCH --job-name=zs-pred
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/zero-shot-%x-%j.out
# Zero-shot greedy predictions only (no scoring; fair_compare.py scores every system the same way).
# GPUs/memory/CPUs are set at submission. Usage: run_zero_shot_predict.slurm MODEL ANNOTATIONS OUTPUT [predict_zero_shot_vlm.py args]
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
model="$1"; annotations="$2"; output="$3"; shift 3
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/zs-pred-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" \
  HF_HUB_OFFLINE=1 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
${PYTHON:-python} predict_zero_shot_vlm.py --model "$model" --annotations "$annotations" --output "$output" "$@"
