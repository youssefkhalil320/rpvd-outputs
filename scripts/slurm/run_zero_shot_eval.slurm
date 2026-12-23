#!/bin/bash
#SBATCH --job-name=zs-eval
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/zero-shot-%x-%j.out

# Zero-shot evaluation on the v2 test split (700 images) for one or more models, run sequentially.
# GPUs/memory/CPUs are set at submission, e.g.
#   sbatch --job-name=zs-qwen72b --gres=gpu:mi210:4 --mem=256G --cpus-per-task=16 \
#     run_zero_shot_eval.slurm Qwen/Qwen2.5-VL-72B-Instruct
# Each model writes outputs/zero_shot_test_v2/<name>_raw.jsonl, then raw and post-search
# (postprocess, snap 0.5) evaluations. Extra predictor args via ZS_ARGS (e.g. ZS_ARGS="--limit 5").

set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
mkdir -p logs outputs/zero_shot_test_v2

job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/zs-eval-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp"
export MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db"
export MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels"
export PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels"
export HF_HUB_OFFLINE=1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"

out=outputs/zero_shot_test_v2
split=(--split-file normalized_gold_v1/real_train_dev_test_split_v2.json --split test)
for model in "$@"; do
  name=$(basename "$model")
  ${PYTHON:-python} predict_zero_shot_vlm.py --model "$model" --output "$out/${name}_raw.jsonl" ${ZS_ARGS:-}
  [[ "${ZS_ARGS:-}" == *--limit* ]] && continue   # smoke runs (--limit): predictions only
  ${PYTHON:-python} postprocess_predictions.py --input "$out/${name}_raw.jsonl" \
    --output "$out/${name}_pp.jsonl" --snap-threshold 0.5
  for kind in raw pp; do
    ${PYTHON:-python} evaluate_real_fields_from_fulltext.py --input "$out/${name}_${kind}.jsonl" \
      --outdir "$out/${name}_${kind}_eval" --synth-data-dir data/SynthPresMerged "${split[@]}" \
      --bootstrap 1000 --seed 42 > /dev/null
  done
  echo "scored $model"
done
