#!/usr/bin/env python3
"""Pseudo-labels for unlabeled prescriptions from greedy + N sampled answers.

Answers are post-processed (markers, fragments, lexicon snap) and grouped by drug key. A page is kept
only when every drug is either confidently present (support >= --keep, out of 1 + N answers) or
confidently absent (support <= --drop); a page with any drug in between is skipped, because a
target missing a real line would teach the model to omit lines. Kept pages get the supported drugs,
in reading order, as training targets. Writes JSONL {key, image, full_text, support}.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from postprocess_predictions import load_lexicon
from vote_answers import drug_key, processed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--images-json", type=Path, default=Path("normalized_gold_v1/unlabeled_pool_v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v2_train.txt"))
    parser.add_argument("--snap-threshold", type=float, default=0.45)
    parser.add_argument("--keep", type=int, default=6)
    parser.add_argument("--drop", type=int, default=2)
    args = parser.parse_args()
    lexicon = load_lexicon(args.lexicon)
    images = {Path(p).stem: p for p in json.loads(args.images_json.read_text())}
    kept, skipped, lines_total = [], Counter(), 0
    for path in args.samples:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            parsed = [processed(t, lexicon, args.snap_threshold) for t in [row["greedy"]] + row["samples"]]
            support, texts, positions = Counter(), defaultdict(Counter), defaultdict(list)
            for answer in parsed:
                if answer is None:
                    continue
                seen = set()
                for position, text in enumerate(answer):
                    key = drug_key(text)
                    if key and key not in seen:
                        seen.add(key)
                        support[key] += 1
                        texts[key][text] += 1
                        positions[key].append(position)
            if any(args.drop < count < args.keep for count in support.values()):
                skipped["uncertain drug"] += 1
                continue
            confident = [k for k, count in support.items() if count >= args.keep]
            if not confident:
                skipped["no confident drug"] += 1
                continue
            confident.sort(key=lambda k: sum(positions[k]) / len(positions[k]))
            lines_total += len(confident)
            kept.append({"key": f"pseudo_{row['key']}", "image": images[row["key"]],
                         "full_text": [texts[k].most_common(1)[0][0] for k in confident],
                         "support": [support[k] for k in confident]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"kept {len(kept)} pages ({lines_total} lines); skipped {dict(skipped)} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
