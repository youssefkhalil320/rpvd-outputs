#!/bin/bash
#SBATCH --job-name=slot-pipeline
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slot-pipeline-%x-%j.out
# Stage "slots": concatenate dev/test answer shards and build slots (fixed dev-chosen settings, list v3).
# Stage "decide": merge verifier outputs, then classifier-only and classifier+verifier test runs (CV on dev),
#                 paired against the current best system.
# Usage: run_slot_pipeline.slurm slots SAMPLES_DIR OUTDIR | decide OUTDIR BASELINE_PER_MEDICATION_CSV
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
if [ "$1" = slots ]; then
  s="$2"; o="$3"; mkdir -p "$o"
  cat "$s"/dev_n8_s*.jsonl > "$s/dev_n8.jsonl"; cat "$s"/test_n8_s*.jsonl > "$s/test_n8.jsonl"
  echo "dev $(wc -l < "$s/dev_n8.jsonl") test $(wc -l < "$s/test_n8.jsonl")"
  ${PYTHON:-python} slot_vote.py --dev-samples "$s/dev_n8.jsonl" --test-samples "$s/test_n8.jsonl" \
    --lexicon data/drug_lexicon_v3_train.txt --fixed 0.1,0.2,0.5,0.0,0 --outdir "$o"
else
  o="$2"; base="$3"
  for split in dev test; do
    ${PYTHON:-python} verify_slots.py merge --slots "$o/${split}_slots.jsonl" \
      --verifier-outputs "$o"/verifier/q8b_${split}_s*.jsonl --output "$o/${split}_slots_v8b.jsonl"
  done
  ${PYTHON:-python} slot_decide.py --dev-slots "$o/dev_slots.jsonl" --test-slots "$o/test_slots.jsonl" \
    --outdir "$o/decide_base" --baseline "$base"
  ${PYTHON:-python} slot_decide.py --dev-slots "$o/dev_slots_v8b.jsonl" --test-slots "$o/test_slots_v8b.jsonl" \
    --outdir "$o/decide_v8b" --verifier --baseline "$base"
fi
