#!/usr/bin/env python3
"""Pseudo-labels v2: search v2 + voting support, with the filter calibrated on dev.

Every answer (greedy + N samples) is processed with search v2 (dev-chosen parameters of search_vote.py)
and drugs are grouped by drug key. A drug is kept with support >= keep (out of 1 + N); a page is skipped
when any drug has drop < support < keep (an uncertain drug would make the target miss a line), or when
no drug is kept. keep = drop + 1 keeps every page (plain voting, as in the best test system).

`calibrate` runs each filter on labelled dev samples (the labeller's own dev answers) and reports what
the pseudo-labels would look like there: pages kept, lines per page, line precision (exact canonical
name match) and complete pages (every gold drug exactly read, nothing extra). `build` writes JSONL
{key, image, full_text, support} for one filter. Pages whose label overlaps a dev/test gold page
(name Jaccard >= 0.6, >= 2 drugs each; the split's own leakage rule) are dropped.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import name_key
from rl_reward import _golds, _match
from search_v2 import Searcher
from search_vote import parse
from vote_answers import drug_key

SEARCH_PARAMS = (0.1, 0.2, 0.5, 0.0)  # alpha, beta, threshold, margin chosen on dev (search_vote 8B RL)
# name: (keep, drop, complete). complete = the label must have at least the median number of lines of the
# answers, so a page whose illegible lines were dropped (low support = unreadable, not absent) is skipped.
FILTERS = {"strict": (6, 2, False), "mid": (5, 3, False), "loose": (5, 4, False), "vote4": (4, 3, False),
           "strict_c": (6, 2, True), "mid_c": (5, 3, True), "loose_c": (5, 4, True), "vote4_c": (4, 3, True)}


def supports(searcher: Searcher, row: dict) -> tuple[Counter, dict, dict, float]:
    support, texts, positions, sizes = Counter(), defaultdict(Counter), defaultdict(list), []
    for answer in [parse(t) for t in [row["greedy"]] + row["samples"]]:
        if answer is None:
            continue
        seen = set()
        lines = searcher.process_record(answer, SEARCH_PARAMS)
        sizes.append(len(lines))
        for position, line in enumerate(lines):
            key = drug_key(line)
            if key and key not in seen:
                seen.add(key); support[key] += 1; texts[key][line] += 1; positions[key].append(position)
    return support, texts, positions, float(np.median(sizes)) if sizes else 0.0


def label(stats, keep: int, drop: int, complete: bool) -> tuple[list[str], list[int]] | None:
    support, texts, positions, median_lines = stats
    if any(drop < c < keep for c in support.values()):
        return None
    kept = sorted((k for k, c in support.items() if c >= keep), key=lambda k: sum(positions[k]) / len(positions[k]))
    if not kept or (complete and len(kept) < median_lines):
        return None
    return [texts[k].most_common(1)[0][0] for k in kept], [support[k] for k in kept]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def calibrate(searcher: Searcher, samples: Path) -> dict:
    rows = load(samples)
    stats = [supports(searcher, r) for r in rows]
    out = {}
    for name, (keep, drop, complete) in FILTERS.items():
        pages = lines = exact = n_complete = gold_lines = 0
        for row, s in zip(rows, stats):
            result = label(s, keep, drop, complete)
            if result is None:
                continue
            golds = _golds(row["gold_medications"])
            pairs, omissions, insertions = _match(golds, result[0])
            n_exact = sum(1 for _, _, kind in pairs if kind == "EXACT")
            pages += 1; lines += len(result[0]); exact += n_exact; gold_lines += len(golds)
            n_complete += int(n_exact == len(golds) == len(result[0]))
        out[name] = {"keep": keep, "drop": drop, "complete": complete, "pages_kept": pages, "pages_kept_frac": round(pages / len(rows), 3),
                     "lines_per_page": round(lines / max(pages, 1), 2),
                     "line_precision_exact": round(exact / max(lines, 1), 3),
                     "gold_recall_on_kept_pages": round(exact / max(gold_lines, 1), 3),
                     "complete_pages_frac": round(n_complete / max(pages, 1), 3)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--dev-samples", type=Path, required=True); c.add_argument("--output", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--samples", type=Path, nargs="+", required=True)
    b.add_argument("--images-json", type=Path, nargs="+", required=True)
    b.add_argument("--filters", nargs="+", default=list(FILTERS))
    b.add_argument("--output-prefix", type=Path, required=True, help="Writes <prefix>_<filter>.jsonl")
    args = parser.parse_args()
    evaluator.NAME_MATCH = "canonical"
    searcher = Searcher(Path("data/drug_lexicon_v2_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"),
                        Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                        Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    if args.cmd == "calibrate":
        result = calibrate(searcher, args.dev_samples)
        args.output.write_text(json.dumps(result, indent=1)); print(json.dumps(result, indent=1))
        return 0

    split = json.loads(Path("normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
    held = set(split["dev"]) | set(split["test"]) | set(split["excluded"])
    held_names = [names for item in json.loads(Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())
                  if Path(item["image_filename"]).stem in held
                  for names in [{name_key(m.get("medication_name") or "") for m in item.get("medications") or []} - {""}]
                  if len(names) >= 2]
    images = {Path(p).stem: p for path in args.images_json for p in json.loads(path.read_text())}
    rows = [r for path in args.samples for r in load(path) if r["key"] in images]
    stats = [supports(searcher, r) for r in rows]
    for name in args.filters:
        keep, drop, complete = FILTERS[name]
        kept, skipped = [], Counter()
        for row, s in zip(rows, stats):
            result = label(s, keep, drop, complete)
            if result is None:
                skipped["uncertain or empty"] += 1; continue
            names = {name_key(t) for t in result[0]} - {""}
            if len(names) >= 2 and any(len(names & h) / len(names | h) >= 0.6 for h in held_names):
                skipped["overlaps dev/test gold"] += 1; continue
            kept.append({"key": f"pseudo_{row['key']}", "image": images[row["key"]], "full_text": result[0], "support": result[1]})
        path = Path(f"{args.output_prefix}_{name}.jsonl"); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        print(f"{name}: kept {len(kept)}/{len(rows)} pages, {sum(len(r['full_text']) for r in kept)} lines; "
              f"skipped {dict(skipped)} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
