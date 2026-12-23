#!/bin/bash
#SBATCH --job-name=sample-best
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sample-best-%x-%j.out
# Greedy + 8 samples from a run's best dev checkpoint (epoch_N or seen_N in dev_eval/summary.json).
# Usage: run_sample_best.slurm RUN_DIR BASE_MODEL SPLIT OUTPUT NUM_SHARDS SHARD_INDEX [extra sample_n_answers args]
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
run_dir="$1"; base="$2"; split="$3"; output="$4"; shards="$5"; shard="$6"; shift 6
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/sample-best-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
adapter=$(${PYTHON:-python} -c "
import json; rows=json.load(open('$run_dir/dev_eval/summary.json')); b=max(rows,key=lambda r:r['dev_pp/name_f1'])
print('$run_dir/dev_eval/'+(f\"epoch_{b['epoch']}\" if 'epoch' in b else f\"seen_{b['images_seen']}\")+'_adapter')")
mkdir -p "$(dirname "$output")"
echo "checkpoint: $adapter"; echo "$adapter" > "${output%.jsonl}.checkpoint.txt"
${PYTHON:-python} sample_n_answers.py --model "$base" --adapter "$adapter" --processor "$base" \
  --split "$split" --n 8 --num-shards "$shards" --shard-index "$shard" --output "$output" "$@"
