#!/bin/bash
# Reproduce the paper's numbers from the released model outputs, on CPU only (no GPU, no model weights).
# Prerequisites: the released outputs unpacked into ./outputs, and the Rosheta dataset downloaded (see README).
# Usage: bash scripts/00_cpu_reproduce.sh /path/to/rosheta
set -euo pipefail; source scripts/env.sh
rosheta="$1"
"$PYTHON" prepare_data.py --rosheta "$rosheta"
"$PYTHON" restore_gold.py

echo "== 1. Re-score every released prediction file (583 files; writes per_medication.csv next to each results.json)"
"$PYTHON" check_numbers.py --write --workers "${WORKERS:-16}"

echo "== 2. Re-run the decide step of every nine-reading pipeline from its released slots and verifier scores"
fail=0
for d in outputs/cheap9 outputs/generality/pipeline/* outputs/paper/pipeline/*; do
  [[ -f "$d/dev_slots_vt.jsonl" && -f "$d/test_slots_vt.jsonl" && -f "$d/decide_vt/test_pred.jsonl" ]] || continue
  tmp=$(mktemp -d)
  "$PYTHON" slot_decide.py --dev-slots "$d/dev_slots_vt.jsonl" --test-slots "$d/test_slots_vt.jsonl" --outdir "$tmp" --verifier > /dev/null
  if cmp -s "$tmp/test_pred.jsonl" "$d/decide_vt/test_pred.jsonl"; then echo "identical  $d"; else echo "DIFFERENT  $d"; fail=1; fi
  rm -rf "$tmp"
done

echo "== 3. Re-build the main system's slots from its released readings (propose step)"
tmp=$(mktemp -d)
"$PYTHON" slot_vote.py --dev-samples outputs/cheap9/dev_answers.jsonl --test-samples outputs/cheap9/test_answers.jsonl \
  --lexicon "$SEARCH_LIST" --fixed "$STAGE_SEARCH" --outdir "$tmp" > /dev/null
"$PYTHON" - "$tmp" <<'PY'
import json, sys
for split in ("dev", "test"):
    load = lambda p: [{k: v for k, v in json.loads(l).items() if k != "slots"} | {"slots": [{k: v for k, v in s.items() if k != "verifier"} for s in json.loads(l)["slots"]]}
                      for l in open(p, encoding="utf-8").read().split("\n") if l.strip()]
    a, b = load(f"{sys.argv[1]}/{split}_slots.jsonl"), load(f"outputs/cheap9/{split}_slots_vt.jsonl")
    print(f"{split}: {sum(x == y for x, y in zip(a, b))}/{len(b)} pages with identical slots")
PY
rm -rf "$tmp"

echo "== 4. Paper statistics (bootstrap CIs, paired tests, breakdowns, risk-coverage, workload, shared settings),"
echo "      recomputed and compared with the released copies"
keep=$(mktemp -d); cp outputs/final_gaps/{breakdowns,size_paired,workload,shared_decide_dev}.json "$keep/"
"$PYTHON" final_gaps_numbers.py > /dev/null
"$PYTHON" workload_accounting.py > /dev/null
"$PYTHON" shared_decide_ablation.py > /dev/null
"$PYTHON" e5_selective.py --dev-slots outputs/cheap9/dev_slots_vt.jsonl --test-slots outputs/cheap9/test_slots_vt.jsonl --outdir "$keep/e5"
"$PYTHON" - "$keep" <<'PY' || fail=1
import json, sys
k = sys.argv[1]
pairs = [(f"{k}/{n}.json", f"outputs/final_gaps/{n}.json") for n in ("breakdowns", "size_paired", "workload", "shared_decide_dev")]
pairs.append(("outputs/paper/e5/main8b/e5.json", f"{k}/e5/e5.json"))
bad = 0
for released, recomputed in pairs:
    same = json.load(open(released)) == json.load(open(recomputed))
    print(("identical  " if same else "DIFFERENT  ") + released.replace(k + "/", "outputs/final_gaps/"))
    bad += not same
sys.exit(bad)
PY
echo "all_systems_ci.csv (CIs of every system in the paper): outputs/final_gaps/all_systems_ci.csv"
rm -rf "$keep"
exit $fail
