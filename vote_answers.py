#!/usr/bin/env python3
"""Line-level self-consistency voting over greedy + N sampled answers, scored on the real evaluator.

Each answer is parsed and post-processed (strip markers, merge fragments, lexicon snap). Its lines are
grouped by drug key (canonical form of the leading name words); a drug is kept when it appears in at
least `k` of the answers, using its most frequent line text, ordered by mean position. For every k the
voted output is scored on --split (canonical matching, safety metric) and compared with the greedy answer.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_real_fields_from_fulltext import clean_pred_line
from postprocess_predictions import load_lexicon, postprocess_lines
from qwen3vl_extract_synthpres import extract_fulltext_object


def drug_key(line: str) -> str:
    words = []
    for word in clean_pred_line(line).split():
        if words and re.search(r"\d", word):
            break
        words.append(word)
    return "".join(words[:3])


def processed(text: str, lexicon, threshold: float) -> list[str] | None:
    try:
        lines = [m["full_text"] for m in extract_fulltext_object(text)["medicines"]]
    except Exception:
        return None
    return [item["text"] for item in postprocess_lines(lines, lexicon, threshold)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v2_train.txt"))
    parser.add_argument("--snap-threshold", type=float, default=0.4)
    args = parser.parse_args()
    lexicon = load_lexicon(args.lexicon)
    rows = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = []
    for row in rows:
        texts = [row["greedy"]] + row["samples"]
        answers.append((row, [processed(t, lexicon, args.snap_threshold) for t in texts]))
    n_answers = len(answers[0][1])
    args.outdir.mkdir(parents=True, exist_ok=True)

    def write(name: str, outputs: dict[str, list[str]]) -> Path:
        path = args.outdir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row, _ in answers:
                handle.write(json.dumps({"key": row["key"], "image_filename": row["image_filename"],
                                         "gold_medications": row["gold_medications"],
                                         "full_text": outputs[row["key"]], "error": ""}, ensure_ascii=False) + "\n")
        return path

    variants = {"greedy": {row["key"]: (parsed[0] or []) for row, parsed in answers}}
    for k in range(1, n_answers + 1):
        voted = {}
        for row, parsed in answers:
            support, texts, positions = Counter(), defaultdict(Counter), defaultdict(list)
            for lines in parsed:
                if lines is None:
                    continue
                seen = set()
                for position, line in enumerate(lines):
                    key = drug_key(line)
                    if key and key not in seen:
                        seen.add(key)
                        support[key] += 1
                        texts[key][line] += 1
                        positions[key].append(position)
            kept = [key for key, count in support.items() if count >= k]
            kept.sort(key=lambda key: sum(positions[key]) / len(positions[key]))
            voted[row["key"]] = [texts[key].most_common(1)[0][0] for key in kept]
        variants[f"vote_k{k}"] = voted
    summary = {}
    for name, outputs in variants.items():
        path = write(name, outputs)
        outdir = args.outdir / f"{name}_eval"
        subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path),
                        "--outdir", str(outdir), "--gold-from-annotations", "--name-match", "canonical",
                        "--safety-lexicon", "data/drug_lexicon_v2_external.txt",
                        "--synth-data-dir", "data/SynthPresMerged",
                        "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json",
                        "--split", args.split, "--bootstrap", "1"], check=True, stdout=subprocess.DEVNULL)
        o = json.loads((outdir / "results.json").read_text())["overall"]
        summary[name] = {"f1": o["name_f1"], "recall": o["name_recall"], "precision": o["name_precision"],
                         "insertions": o["insertions"], "omissions": o["omissions"],
                         "wrong_real_drug_per_line": o["safety"]["wrong_real_drug_per_predicted_line"]}
        print(f"{name:10} F1 {100 * o['name_f1']:5.1f} R {100 * o['name_recall']:5.1f} P {100 * o['name_precision']:5.1f}"
              f" wrong-real-drug {100 * o['safety']['wrong_real_drug_per_predicted_line']:4.1f}%", flush=True)
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
