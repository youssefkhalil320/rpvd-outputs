#!/bin/bash
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch round_dec03_infer.slurm <adapter dir | best:<training output dir>> <items.jsonl> <outdir> [extra train_verifier args]
# best:<dir> picks the epoch with the highest dev item accuracy in <dir>/dev_eval/summary.json (the v1 rule).
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/infer-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
adapter=$1; items=$2; outdir=$3; shift 3
if [[ $adapter == best:* ]]; then
  d=${adapter#best:}
  e=$(${PYTHON:-python} -c "import json;s=json.load(open('$d/dev_eval/summary.json'));print(max(s,key=lambda x:x['accuracy'])['epoch'])")
  adapter=$d/dev_eval/epoch_${e}_adapter; echo "best epoch $e -> $adapter"
fi
${PYTHON:-python} train_verifier.py --output-dir "$outdir" --eval-only "$items" --adapter "$adapter" "$@"
