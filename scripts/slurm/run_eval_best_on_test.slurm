#!/bin/bash
#SBATCH --job-name=test-eval
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/test-eval-%x-%j.out

# Test evaluation of a finished training run, using the checkpoint with the best dev post-search F1
# (dev_eval/summary.json). Queue with --dependency=afterok:<training job>.
# Usage: run_eval_best_on_test.slurm RUN_DIR BASE_MODEL MERGE_ADAPTER|- PROCESSOR [SNAP=0.4]
#   RUN_DIR      training output dir (has dev_eval/summary.json and dev_eval/<tag>_adapter)
#   BASE_MODEL   model id or merged-model dir the run trained on
#   MERGE_ADAPTER adapter merged into the base before the run's LoRA ("-" for none)
#   PROCESSOR    dir/id with the processor the run used (e.g. RUN_DIR/final_adapter)
# Results: outputs/test_eval_v2/<run name>/ (raw and post-search, canonical matching, original gold,
# safety metric). These are reporting numbers; choose what to combine on dev.
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
run_dir="$1"; base_model="$2"; merge_adapter="$3"; processor="$4"; snap="${5:-0.4}"
name=$(basename "$run_dir"); out=outputs/test_eval_v2/$name; mkdir -p "$out"
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/test-eval-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"

tag=$(${PYTHON:-python} - "$run_dir" <<'EOF'
import json, sys
rows = json.load(open(f"{sys.argv[1]}/dev_eval/summary.json"))
best = max(rows, key=lambda r: r["dev_pp/name_f1"])
tag = f"epoch_{best['epoch']}" if "epoch" in best else f"seen_{best['images_seen']}"
print(tag)
print(f"best dev checkpoint {tag}: dev post-search F1 {best['dev_pp/name_f1']:.4f}", file=sys.stderr)
EOF
)
echo "$tag" > "$out/selected_checkpoint.txt"
merge=(); [[ "$merge_adapter" != "-" ]] && merge=(--merge-adapter "$merge_adapter")
${PYTHON:-python} predict_with_adapter.py --base-model "$base_model" "${merge[@]}" \
  --adapter "$run_dir/dev_eval/${tag}_adapter" --processor "$processor" --output "$out/raw.jsonl"
${PYTHON:-python} postprocess_predictions.py --input "$out/raw.jsonl" --output "$out/pp.jsonl" \
  --lexicon data/drug_lexicon_v2_train.txt --snap-threshold "$snap"
for kind in raw pp; do
  for gold in original; do
    ann=normalized_gold_v1/merged_normalized_gold_annotations.json
    ${PYTHON:-python} evaluate_real_fields_from_fulltext.py --input "$out/$kind.jsonl" --outdir "$out/${kind}_${gold}_eval" \
      --annotations "$ann" --gold-from-annotations --name-match canonical \
      --safety-lexicon data/drug_lexicon_v2_external.txt --synth-data-dir data/SynthPresMerged \
      --split-file normalized_gold_v1/real_train_dev_test_split_v2.json --split test --bootstrap 1000 --seed 42 > /dev/null
  done
done
${PYTHON:-python} - "$out" "$tag" <<'EOF'
import json, sys
out, tag = sys.argv[1], sys.argv[2]
summary = {"checkpoint": tag}
for kind in ("raw", "pp"):
    for gold in ("original",):
        r = json.load(open(f"{out}/{kind}_{gold}_eval/results.json")); o = r["overall"]
        summary[f"{kind}_{gold}"] = {"name_f1": o["name_f1"], "ci": r["bootstrap_95_ci"]["name_f1"],
                                     "recall": o["name_recall"], "precision": o["name_precision"],
                                     "wrong_real_drug_per_line": o["safety"]["wrong_real_drug_per_predicted_line"]}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
EOF
