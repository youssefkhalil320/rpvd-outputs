#!/usr/bin/env python3
"""Search v2 + voting: every answer (greedy + samples) is processed with search_v2 snapping, then plain
voting keeps drugs present in >= k answers. Search parameters (wider grid than search_v2.py) and k are
chosen on dev by name F1; the chosen setting is scored once on test. A second choice maximises dev F1
subject to a wrong-real-drug cap.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from qwen3vl_extract_synthpres import extract_fulltext_object
from search_v2 import Searcher, evaluate
from vote_answers import drug_key


def parse(text):
    try:
        return [m["full_text"] for m in extract_fulltext_object(text)["medicines"]]
    except Exception:
        return None


def vote(answers, k):
    support, texts, positions = Counter(), defaultdict(Counter), defaultdict(list)
    for lines in answers:
        if lines is None:
            continue
        seen = set()
        for position, line in enumerate(lines):
            key = drug_key(line)
            if key and key not in seen:
                seen.add(key); support[key] += 1; texts[key][line] += 1; positions[key].append(position)
    kept = sorted((key for key, c in support.items() if c >= k), key=lambda key: sum(positions[key]) / len(positions[key]))
    return [texts[key].most_common(1)[0][0] for key in kept]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-samples", type=Path, required=True)
    parser.add_argument("--test-samples", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--max-wrong-drug", type=float, default=0.35)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    searcher = Searcher(Path("data/drug_lexicon_v2_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"),
                        Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                        Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))

    def load(path):
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        return [(r, [parse(t) for t in [r["greedy"]] + r["samples"]]) for r in rows]

    def write(data, params, k, path):
        with path.open("w", encoding="utf-8") as handle:
            for row, answers in data:
                processed = [None if a is None else searcher.process_record(a, params) for a in answers]
                lines = (processed[0] or []) if k == 0 else vote(processed, k)
                handle.write(json.dumps({"key": row["key"], "image_filename": row["image_filename"],
                                         "gold_medications": row["gold_medications"], "full_text": lines,
                                         "error": ""}, ensure_ascii=False) + "\n")
        return path

    dev, test = load(args.dev_samples), load(args.test_samples)
    grid = {}
    for params in itertools.product([0.05, 0.1, 0.2], [0.1, 0.2, 0.3], [0.5, 0.6, 0.7], [0, 0.03, 0.08]):
        for k in [0, 3, 4, 5]:
            name = "a{}_b{}_t{}_m{}_k{}".format(*params, k)
            path = write(dev, params, k, args.outdir / f"dev_{name}.jsonl")
            grid[name] = {"params": list(params), "k": k, **evaluate(path, "dev", args.outdir / f"dev_{name}_eval", 1)}
            path.unlink()
            print(name, round(grid[name]["f1"], 4), round(grid[name]["wrong_real_drug_per_line"], 3), flush=True)
    best = max(grid.values(), key=lambda v: v["f1"])
    best_greedy = max((v for v in grid.values() if v["k"] == 0), key=lambda v: v["f1"])
    safe = max((v for v in grid.values() if v["wrong_real_drug_per_line"] <= args.max_wrong_drug),
               key=lambda v: v["f1"], default=None)
    result = {"dev": {"best": best, "best_greedy": best_greedy, "best_under_cap": safe}, "test": {}}
    for label, choice in (("best", best), ("best_greedy", best_greedy), ("best_under_cap", safe)):
        if choice:
            path = write(test, tuple(choice["params"]), choice["k"], args.outdir / f"test_{label}.jsonl")
            result["test"][label] = {"params": choice["params"], "k": choice["k"],
                                     **evaluate(path, "test", args.outdir / f"test_{label}_eval", 1000)}
    (args.outdir / "grid_dev.json").write_text(json.dumps(grid, indent=1))
    (args.outdir / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
