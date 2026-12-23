#!/bin/bash
#SBATCH --job-name=ocr
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/ocr-%x-%j.out
# One OCR baseline run (ocr_baselines.py). GPUs/memory/CPUs are set at submission.
# Usage: run_ocr_baseline.slurm PYTHON ENGINE [ocr_baselines.py args]
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
python="$1"; shift
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/ocr-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" \
  HF_HUB_OFFLINE=1 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
"$python" ocr_baselines.py "$@"
