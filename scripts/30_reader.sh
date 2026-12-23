#!/bin/bash
# Train an RPVD reader: SFT (real pages + line crops [+ pseudo-labels]) -> merge best dev epoch -> GRPO with the
# lexicon reward -> best dev checkpoint. Identical hyper-parameters at every size.
# Usage: bash scripts/30_reader.sh {8b|4b|2b|g4b} [EXTRA_JSONL]
#   EXTRA_JSONL defaults to data/extra_crops_v3_sd2.jsonl (crops + pseudo-labels, the paper's readers) when it
#   exists, else data/extra_crops_v3_only.jsonl (crops only = the paper's "without pseudo-labels" reader).
# Measured wall time on one 64 GB AMD MI210: 8B SFT 7.5 h + GRPO 9.6 h; 4B 5.9 h + 7.4 h; 2B 4.2 h + 4.9 h;
# Gemma-3-4B SFT 8.2 h.
set -euo pipefail; source scripts/env.sh
size="$1"
case "$size" in
  8b) base=Qwen/Qwen3-VL-8B-Instruct ;; 4b) base=Qwen/Qwen3-VL-4B-Instruct ;;
  2b) base=Qwen/Qwen3-VL-2B-Instruct ;; g4b) base=google/gemma-3-4b-it ;;
  *) echo "size must be 8b, 4b, 2b or g4b"; exit 1 ;;
esac
extra="${2:-}"
if [[ -z "$extra" ]]; then
  if [[ -f data/extra_crops_v3_sd2.jsonl ]]; then extra=data/extra_crops_v3_sd2.jsonl; else extra=data/extra_crops_v3_only.jsonl; fi
fi
out=outputs/readers/$size
echo "reader $size from $base with extra training items $extra"
wrap run_qwen3vl_2b_real_sft_train.slurm "${out}_sft" --model "$base" --real-annotations "$TRAIN_LABELS" \
  --real-lexicon "$TRAIN_LIST" --real-name-match canonical --real-snap-threshold 0.45 \
  --extra-train-jsonl "$extra" --epochs 4
wrap run_merge.slurm --base-model "$base" --best-of "${out}_sft" --processor "${out}_sft/final_adapter" --output "${out}_sft_merged"
wrap run_qwen3vl_2b_grpo.slurm "${out}_rl" --model "$base" --sft-adapter "${out}_sft_merged" --merged-dir "${out}_sft_merged" \
  --annotations "$TRAIN_LABELS" --learning-rate 1e-5 --epochs 2 --eval-every 490 --lexicon "$TRAIN_LIST" \
  --name-match canonical --snap-threshold 0.45
echo "reader: run ${out}_rl on top of ${out}_sft_merged (best dev checkpoint is picked from ${out}_rl/dev_eval/summary.json)"
