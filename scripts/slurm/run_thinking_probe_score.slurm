#!/bin/bash
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Thinking probe, dev scoring step (outputs/thinking_probe/PREREGISTRATION.md).
# Usage: run_thinking_probe_score.slurm NAME MODEL THINKING_OFF_DEV_F1
# If more than 5% of pages overran 8,192 tokens and no rerun exists, it submits one rerun of those pages at
# 16,384 and resubmits itself to score after the rerun.
set -uo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
name="$1"; model="$2"; off="$3"; O=outputs/thinking_probe
${PYTHON:-python} score_thinking_probe.py "$name" "$off"
rc=$?
if [[ $rc -eq 3 ]]; then
  ${PYTHON:-python} - "$name" <<'EOF'
import json, sys
from pathlib import Path
name = sys.argv[1]; O = Path("outputs/thinking_probe")
keys = set(O.joinpath(f"{name}_overrun_keys.txt").read_text().split())
ann = Path("normalized_gold_v1/dev_v2_annotations.json")
rows = []
for a in json.loads(ann.read_text()):
    p = Path(a["image_path"]); p = p if p.is_absolute() else ann.parent.parent / p
    if p.stem in keys:
        rows.append({**a, "image_path": str(p.resolve())})
assert len(rows) == len(keys), (len(rows), len(keys))
O.joinpath(f"{name}_overrun_annotations.json").write_text(json.dumps(rows))
print(f"{len(rows)} overrun pages to rerun at 16,384")
EOF
  j=$(sbatch --parsable --job-name=think-rerun16k-${name:0:12} --gres=gpu:mi210:2 --mem=128G --cpus-per-task=16 \
      run_zero_shot_predict.slurm "$model" $O/${name}_overrun_annotations.json $O/${name}_dev_rerun16k.jsonl \
      --thinking --max-new-tokens 16384)
  k=$(sbatch --parsable --dependency=afterany:$j --job-name=think-score-${name:0:12} \
      run_thinking_probe_score.slurm "$name" "$model" "$off")
  echo "$name: rerun16k $j, rescore $k" | tee -a $O/jobs.txt
  exit 0
fi
exit $rc
