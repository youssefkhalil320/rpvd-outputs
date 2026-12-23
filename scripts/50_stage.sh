#!/bin/bash
# The decision stage on nine readings: propose (slots + lexicon search with one fixed setting) -> verify (8B
# verifier) -> decide (keep/drop classifier fit on dev with 5-fold cross-validation by page) -> score on test.
# Usage: bash scripts/50_stage.sh DIR      (DIR holds dev_answers.jsonl and test_answers.jsonl)
# Only the verifier step needs a GPU (1.6 GPU-hours for dev+test on one MI210); the rest runs on CPU in minutes.
# ROBUST=1 (default) salvages lines from looping/truncated answers (fair_compare.robust_parse); every pipeline in the
# paper used it except the main RPVD-8B system (outputs/cheap9), which was built with ROBUST=0.
set -euo pipefail; source scripts/env.sh
d="$1"
"$PYTHON" slot_vote.py --dev-samples "$d/dev_answers.jsonl" --test-samples "$d/test_answers.jsonl" \
  --lexicon "$SEARCH_LIST" --fixed "$STAGE_SEARCH" $([[ "${ROBUST:-1}" == 1 ]] && echo --robust-parse) --outdir "$d"
for split in dev test; do
  rm -f "$d/verifier/${split}_s"*.jsonl
  for i in $(seq 0 $((SHARDS - 1))); do
    wrap run_verify_slots.slurm --slots "$d/${split}_slots.jsonl" --output "$d/verifier/${split}_s$i.jsonl" \
      --adapter "$VERIFIER" --num-shards "$SHARDS" --shard-index "$i"
  done
  "$PYTHON" verify_slots.py merge --slots "$d/${split}_slots.jsonl" --verifier-outputs "$d/verifier/${split}_s"*.jsonl \
    --output "$d/${split}_slots_vt.jsonl"
done
"$PYTHON" slot_decide.py --dev-slots "$d/dev_slots_vt.jsonl" --test-slots "$d/test_slots_vt.jsonl" --outdir "$d/decide_vt" --verifier
evaluate "$d/decide_vt/test_pred.jsonl" "$d/decide_vt/test_eval" test
