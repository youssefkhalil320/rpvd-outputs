#!/bin/bash
# C1 data: line crops of the 980 training pages (3,211 crops), targets from the training labels.
# By default the released line boxes (outputs/grounding/, restored by restore_gold.py) are used. Set REGROUND=1
# to re-run the grounding model instead (Qwen3-VL-8B, gold names given, 4.4 GPU-hours on one MI210).
set -euo pipefail; source scripts/env.sh
if [[ "${REGROUND:-0}" == 1 ]]; then
  "$PYTHON" - <<'PY'
import json; from pathlib import Path
ann = json.load(open("normalized_gold_v1/merged_normalized_gold_annotations.json"))
pages = [{"key": Path(a["image_filename"]).stem, "image": a["image_path"],
          "names": [m["medication_name"] for m in a.get("medications") or [] if m.get("medication_name")]} for a in ann]
Path("outputs/grounding").mkdir(parents=True, exist_ok=True)
json.dump(pages, open("outputs/grounding/all_gold_pages.json", "w"), ensure_ascii=False)
PY
  rm -f outputs/grounding/all_line_8B_s*.jsonl
  for i in $(seq 0 $((SHARDS - 1))); do
    wrap run_ground_names.slurm --pages outputs/grounding/all_gold_pages.json --mode line \
      --num-shards "$SHARDS" --shard-index "$i" --output "outputs/grounding/all_line_8B_s$i.jsonl"
  done
fi
"$PYTHON" build_line_crops.py --annotations "$TRAIN_LABELS" --output data/line_crops_train_v3.jsonl
cp data/line_crops_train_v3.jsonl data/extra_crops_v3_only.jsonl
# C2 pseudo-labels need the unlabelled page pool, which is not distributed. If you have pseudo-label items in the
# same JSONL format, set PSEUDO_LABELS=<file> to build the crops + pseudo-labels training file used by the paper.
if [[ -n "${PSEUDO_LABELS:-}" ]]; then
  cat data/line_crops_train_v3.jsonl "$PSEUDO_LABELS" > data/extra_crops_v3_sd2.jsonl
fi
echo "line crops: $(wc -l < data/line_crops_train_v3.jsonl) items -> data/extra_crops_v3_only.jsonl"
