#!/bin/bash
#SBATCH --job-name=vote
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/vote-%x-%j.out
# Voting (#11) for a finished run: best dev checkpoint -> 8 samples + greedy on dev and test ->
# voting sweep on dev -> k chosen on dev -> test result with that k.
# Usage: run_vote_pipeline.slurm RUN_DIR BASE_MODEL_DIR SNAP
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
run_dir="$1"; base="$2"; snap="$3"; name=$(basename "$run_dir"); out=outputs/voting/$name; mkdir -p "$out"
job_tmp="${SLURM_TMPDIR:-/tmp/${USER}}/vote-${SLURM_JOB_ID:-$$}"
export TMPDIR="${job_tmp}/tmp" MIOPEN_USER_DB_PATH="${job_tmp}/miopen-user-db" \
  MIOPEN_CUSTOM_CACHE_DIR="${job_tmp}/miopen-kernels" PYTORCH_KERNEL_CACHE_PATH="${job_tmp}/torch-kernels" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
adapter=$(${PYTHON:-python} -c "
import json,sys; rows=json.load(open('$run_dir/dev_eval/summary.json')); b=max(rows,key=lambda r:r['dev_pp/name_f1'])
print('$run_dir/dev_eval/'+(f\"epoch_{b['epoch']}\" if 'epoch' in b else f\"seen_{b['images_seen']}\")+'_adapter')")
echo "$adapter" > "$out/selected_checkpoint.txt"
for split in dev test; do
  ${PYTHON:-python} sample_n_answers.py --model "$base" --adapter "$adapter" --processor "$base" \
    --split $split --n 8 --output "$out/${split}_n8.jsonl"
  ${PYTHON:-python} vote_answers.py --samples "$out/${split}_n8.jsonl" --split $split \
    --outdir "$out/$split" --snap-threshold "$snap"
done
${PYTHON:-python} - "$out" <<'PY'
import json, sys
out = sys.argv[1]
dev = json.load(open(f"{out}/dev/summary.json")); test = json.load(open(f"{out}/test/summary.json"))
k = max((n for n in dev if n.startswith("vote_k")), key=lambda n: dev[n]["f1"])
result = {"k_chosen_on_dev": k, "dev": {"greedy": dev["greedy"], "voted": dev[k]},
          "test": {"greedy": test["greedy"], "voted": test[k]}}
json.dump(result, open(f"{out}/result.json", "w"), indent=1)
print(json.dumps(result, indent=1))
PY
