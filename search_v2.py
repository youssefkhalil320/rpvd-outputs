#!/usr/bin/env python3
"""Search v2: context- and frequency-aware drug-name snapping with a confidence gate.

For each post-processed line, the leading 1-3 words are matched against the lexicon (top 10 candidates
per prefix length, normalised Levenshtein). Each candidate gets
    score = distance - alpha * log(1 + train_frequency) - beta * strength_match
where train_frequency counts the drug in TRAIN gold only and strength_match is 1 when a number on the
line equals a strength the product is sold in (eg-drugs product names). The best candidate replaces the
leading words only if its distance <= threshold and its score beats the runner-up by >= margin (or it
is an exact match); otherwise the model's own reading is kept. alpha = beta = margin = 0 reproduces the
plain nearest-entry snap. `tune` sweeps the parameters on dev; `apply` writes a prediction file.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from build_drug_lexicon import brand_part
from evaluate_real_fields_from_fulltext import clean_pred_line, norm
from postprocess_predictions import load_lexicon, merge_fragments, strip_leading_markers


class Searcher:
    def __init__(self, lexicon_path: Path, eg_drugs_csv: Path, annotations: Path, split_file: Path):
        self.lexicon = load_lexicon(lexicon_path)
        lex_set = set(self.lexicon)
        train = set(json.loads(split_file.read_text())["train"])
        self.freq: Counter = Counter()
        for item in json.loads(annotations.read_text()):
            if Path(item["image_filename"]).stem in train:
                for m in item.get("medications") or []:
                    name = brand_part(m.get("medication_name") or "")
                    if name in lex_set:
                        self.freq[name] += 1
        self.strengths: dict[str, set[str]] = defaultdict(set)
        for product in pd.read_csv(eg_drugs_csv)["name"].dropna():
            text = norm(product)
            self.strengths[brand_part(text)].update(re.findall(r"\d+(?:\.\d+)?", str(product)))
        self.cache: dict[str, list[tuple[str, float, int]]] = {}

    def candidates(self, words: list[str]) -> list[tuple[str, float, int]]:
        key = " ".join(words[:3])
        if key not in self.cache:
            found = []
            for k in range(1, min(3, len(words)) + 1):
                for entry, distance, _ in process.extract(" ".join(words[:k]), self.lexicon,
                                                          scorer=Levenshtein.normalized_distance, limit=10):
                    found.append((entry, distance, k))
            self.cache[key] = found
        return self.cache[key]

    def snap_line(self, line: str, alpha: float, beta: float, threshold: float, margin: float) -> tuple[str, bool]:
        words = clean_pred_line(line).split()
        if not words:
            return line, False
        numbers = set(re.findall(r"\d+(?:\.\d+)?", line))
        scored = {}
        for entry, distance, k in self.candidates(words):
            match = 1.0 if numbers & self.strengths.get(entry, set()) else 0.0
            score = distance - alpha * math.log1p(self.freq.get(entry, 0)) - beta * match
            if entry not in scored or score < scored[entry][0]:
                scored[entry] = (score, distance, k)
        ranked = sorted(scored.items(), key=lambda kv: (kv[1][0], -kv[1][2]))
        best_entry, (best_score, best_distance, best_k) = ranked[0]
        runner_up = ranked[1][1][0] if len(ranked) > 1 else math.inf
        if best_distance > threshold or (best_distance > 0 and runner_up - best_score < margin):
            return line, False
        return " ".join([best_entry] + words[best_k:]), True

    def process_record(self, lines: list[str], params) -> list[str]:
        lines = [strip_leading_markers(l) for l in lines if isinstance(l, str) and l.strip()]
        items = merge_fragments([l for l in lines if l], Counter())
        return [self.snap_line(item["text"], *params)[0] for item in items]


def write(searcher: Searcher, raw_path: Path, params, out: Path) -> Path:
    with out.open("w", encoding="utf-8") as handle:
        for line in raw_path.read_text().splitlines():
            record = json.loads(line)
            record["full_text"] = searcher.process_record(record.get("full_text") or [], params)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out


def evaluate(path: Path, split: str, outdir: Path, bootstrap: int) -> dict:
    subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path), "--outdir", str(outdir),
                    "--gold-from-annotations", "--name-match", "canonical",
                    "--safety-lexicon", "data/drug_lexicon_v2_external.txt", "--synth-data-dir", "data/SynthPresMerged",
                    "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json", "--split", split,
                    "--bootstrap", str(bootstrap)], check=True, stdout=subprocess.DEVNULL)
    o = json.loads((outdir / "results.json").read_text())["overall"]
    return {"f1": o["name_f1"], "recall": o["name_recall"], "precision": o["name_precision"],
            "wrong_real_drug_per_line": o["safety"]["wrong_real_drug_per_predicted_line"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-raw", type=Path, required=True, help="Raw dev predictions (full_text) of the model")
    parser.add_argument("--test-raw", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v2_train.txt"))
    parser.add_argument("--eg-drugs-csv", type=Path, default=Path("data/external/eg-drugs/eg_drugs.csv"))
    parser.add_argument("--annotations", type=Path, default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--split-file", type=Path, default=Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    parser.add_argument("--max-wrong-drug", type=float, default=0.45,
                        help="Also report the best dev F1 among settings with wrong-real-drug rate <= this")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    searcher = Searcher(args.lexicon, args.eg_drugs_csv, args.annotations, args.split_file)
    grid = {}
    for alpha, beta, threshold, margin in itertools.product([0, 0.02, 0.05], [0, 0.05, 0.1],
                                                            [0.3, 0.4, 0.5], [0, 0.03, 0.08]):
        name = f"a{alpha}_b{beta}_t{threshold}_m{margin}"
        path = write(searcher, args.dev_raw, (alpha, beta, threshold, margin), args.outdir / f"dev_{name}.jsonl")
        grid[name] = {"params": [alpha, beta, threshold, margin], **evaluate(path, "dev", args.outdir / f"dev_{name}_eval", 1)}
        path.unlink()
        print(name, {k: round(v, 4) for k, v in grid[name].items() if k != "params"}, flush=True)
    plain = max((v for v in grid.values() if v["params"][0] == 0 and v["params"][1] == 0 and v["params"][3] == 0),
                key=lambda v: v["f1"])
    best = max(grid.values(), key=lambda v: v["f1"])
    safe = max((v for v in grid.values() if v["wrong_real_drug_per_line"] <= args.max_wrong_drug),
               key=lambda v: v["f1"], default=None)
    result = {"dev": {"plain_snap": plain, "best_f1": best, "best_f1_under_wrong_drug_cap": safe}, "test": {}}
    for label, choice in (("plain_snap", plain), ("best_f1", best), ("best_f1_under_wrong_drug_cap", safe)):
        if choice is None:
            continue
        path = write(searcher, args.test_raw, tuple(choice["params"]), args.outdir / f"test_{label}.jsonl")
        result["test"][label] = {"params": choice["params"],
                                 **evaluate(path, "test", args.outdir / f"test_{label}_eval", 1000)}
    (args.outdir / "grid_dev.json").write_text(json.dumps(grid, indent=1))
    (args.outdir / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
