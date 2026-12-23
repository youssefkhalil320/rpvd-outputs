#!/usr/bin/env python3
"""Hybrid self-consistency voting: the greedy answer is trusted more than the samples.

A drug in the greedy answer is kept when at least `kg` of the answers (greedy + samples) contain it;
a drug found only in samples needs at least `ks`. Its line text comes from the greedy answer when
present, otherwise the most frequent sampled line. Every (kg, ks) is scored on the --tune split; the
best pair by name F1 is then applied once to the --report split. Plain voting (vote_answers.py) is the
special case kg = ks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from postprocess_predictions import load_lexicon
from vote_answers import drug_key, processed


def vote(parsed: list[list[str] | None], kg: int, ks: int) -> list[str]:
    greedy = parsed[0] or []
    greedy_keys = {drug_key(line): line for line in greedy if drug_key(line)}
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
    kept = [key for key, count in support.items() if count >= (kg if key in greedy_keys else ks)]
    kept.sort(key=lambda key: sum(positions[key]) / len(positions[key]))
    return [greedy_keys.get(key) or texts[key].most_common(1)[0][0] for key in kept]


def score(path: Path, split: str, outdir: Path) -> dict:
    subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path),
                    "--outdir", str(outdir), "--gold-from-annotations", "--name-match", "canonical",
                    "--safety-lexicon", "data/drug_lexicon_v2_external.txt", "--synth-data-dir", "data/SynthPresMerged",
                    "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json", "--split", split,
                    "--bootstrap", "1000" if split == "test" else "1"], check=True, stdout=subprocess.DEVNULL)
    o = json.loads((outdir / "results.json").read_text())["overall"]
    return {"f1": o["name_f1"], "recall": o["name_recall"], "precision": o["name_precision"],
            "wrong_real_drug_per_line": o["safety"]["wrong_real_drug_per_predicted_line"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune-samples", type=Path, required=True)
    parser.add_argument("--report-samples", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v2_train.txt"))
    parser.add_argument("--snap-threshold", type=float, default=0.4)
    args = parser.parse_args()
    lexicon = load_lexicon(args.lexicon)
    args.outdir.mkdir(parents=True, exist_ok=True)

    def load(path: Path):
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        return [(r, [processed(t, lexicon, args.snap_threshold) for t in [r["greedy"]] + r["samples"]]) for r in rows]

    def write(answers, kg, ks, path: Path) -> Path:
        with path.open("w", encoding="utf-8") as handle:
            for row, parsed in answers:
                handle.write(json.dumps({"key": row["key"], "image_filename": row["image_filename"],
                                         "gold_medications": row["gold_medications"],
                                         "full_text": vote(parsed, kg, ks), "error": ""}, ensure_ascii=False) + "\n")
        return path

    tune = load(args.tune_samples)
    n = len(tune[0][1])
    grid = {}
    for kg in range(1, n + 1):
        for ks in range(kg, n + 1):
            name = f"kg{kg}_ks{ks}"
            grid[name] = score(write(tune, kg, ks, args.outdir / f"tune_{name}.jsonl"), "dev", args.outdir / f"tune_{name}_eval")
    best = max(grid, key=lambda k: grid[k]["f1"])
    kg, ks = (int(x[2:]) for x in best.split("_"))
    report = load(args.report_samples)
    result = {"chosen_on_dev": best, "dev": grid[best],
              "dev_plain_vote_best": max((v for k, v in grid.items() if k.split("_")[0][2:] == k.split("_")[1][2:]),
                                         key=lambda v: v["f1"]),
              "test": score(write(report, kg, ks, args.outdir / f"report_{best}.jsonl"), "test", args.outdir / f"report_{best}_eval")}
    (args.outdir / "grid_dev.json").write_text(json.dumps(grid, indent=1))
    (args.outdir / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
