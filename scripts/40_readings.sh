#!/bin/bash
# Nine readings per page (greedy + 8 samples at temperature 1.0) on dev and test.
# Usage:
#   bash scripts/40_readings.sh trained RUN_DIR MERGED_DIR OUT     # an RPVD reader from 30_reader.sh
#   bash scripts/40_readings.sh zeroshot MODEL_ID OUT              # any Hugging Face VLM, zero-shot
# Writes OUT/{dev,test}_answers.jsonl.
set -euo pipefail; source scripts/env.sh
mode="$1"; shift
if [[ "$mode" == trained ]]; then run="$1"; merged="$2"; out="$3"; else model="$1"; out="$2"; fi
mkdir -p "$out/shards"
for split in dev test; do
  rm -f "$out/shards/${split}_s"*.jsonl
  for i in $(seq 0 $((SHARDS - 1))); do
    if [[ "$mode" == trained ]]; then
      wrap run_sample_best.slurm "$run" "$merged" "$split" "$out/shards/${split}_s$i.jsonl" "$SHARDS" "$i" \
        --n 8 --batch 8 --temperature 1.0
    else
      wrap run_sample_n_answers.slurm --model "$model" --processor "$model" --split "$split" --n 8 --batch 8 \
        --temperature 1.0 --num-shards "$SHARDS" --shard-index "$i" --output "$out/shards/${split}_s$i.jsonl"
    fi
  done
  cat "$out/shards/${split}_s"*.jsonl > "$out/${split}_answers.jsonl"
done
echo "readings: $out/{dev,test}_answers.jsonl"
