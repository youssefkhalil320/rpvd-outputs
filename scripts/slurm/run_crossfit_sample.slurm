#!/bin/bash
#SBATCH --job-name=cf-sample
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/cf-sample-%x-%j.out
# Greedy + 8 samples on a crossfit fold's held-out half ("test" key of the fold file), from the run's best dev checkpoint.
# Usage: run_crossfit_sample.slurm RUN_DIR FOLD_FILE OUTPUT NUM_SHARDS SHARD_INDEX
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
run_dir="$1"; fold="$2"; output="$3"; shards="$4"; shard="$5"
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/cf-sample-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
adapter=$(${PYTHON:-python} -c "
import json; rows=json.load(open('$run_dir/dev_eval/summary.json')); b=max(rows,key=lambda r:r['dev_pp/name_f1'])
print('$run_dir/dev_eval/epoch_%d_adapter' % b['epoch'])")
echo "checkpoint: $adapter"
${PYTHON:-python} sample_n_answers.py --model Qwen/Qwen3-VL-8B-Instruct --adapter "$adapter" \
  --processor "$run_dir/final_adapter" --split-file "$fold" --split test --n 8 \
  --num-shards "$shards" --shard-index "$shard" --output "$output"
