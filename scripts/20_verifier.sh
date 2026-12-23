#!/bin/bash
# C4: the cross-fitted 8B verifier.
#  1. two 8B readers, each trained on one half of the training pages (normalized_gold_v1/crossfit_v1_fold{0,1}.json)
#  2. each reads its held-out half: greedy + 8 samples
#  3. slots from those readings become multiple-choice items (build_verifier_data.py)
#  4. LoRA on Qwen3-VL-8B-Instruct, 2 epochs; the epoch-2 adapter is the verifier used everywhere.
# Measured on one MI210: each fold reader 1.7 h + its held-out readings 1.7 h; verifier training 4.3 h.
# Set USE_RELEASED_CROSSFIT=1 to start from the released held-out readings
# (outputs/crossfit/fold*_heldout_n8_s*.jsonl).
set -euo pipefail; source scripts/env.sh
if [[ "${USE_RELEASED_CROSSFIT:-0}" != 1 ]]; then
  for f in 0 1; do
    wrap run_qwen3vl_2b_real_sft_train.slurm outputs/crossfit/8b_fold$f --model Qwen/Qwen3-VL-8B-Instruct \
      --real-lexicon "$TRAIN_LIST" --real-name-match canonical --real-snap-threshold 0.45 \
      --real-split-file normalized_gold_v1/crossfit_v1_fold$f.json --epochs 4
    rm -f outputs/crossfit/fold${f}_heldout_n8_s*.jsonl
    for i in $(seq 0 $((SHARDS - 1))); do
      wrap run_crossfit_sample.slurm outputs/crossfit/8b_fold$f normalized_gold_v1/crossfit_v1_fold$f.json \
        outputs/crossfit/fold${f}_heldout_n8_s$i.jsonl "$SHARDS" "$i"
    done
  done
fi
# Dev items come from the dev slots of an earlier 8B reader (released: outputs/slot_vote/8b_rl_lexv3c10/dev_slots.jsonl);
# they are used only to report verifier accuracy per epoch, not to choose anything for the test set.
"$PYTHON" build_verifier_data.py --outdir outputs/verifier_data
wrap run_train_verifier.slurm --output-dir outputs/verifier_8b_v1 --epochs 2
echo "verifier: outputs/verifier_8b_v1/dev_eval/epoch_2_adapter"
