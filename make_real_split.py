#!/usr/bin/env python3
"""Split the real normalized-gold images into a small tuning dev set and a held-out test set.

Stratified by primary language x medication-count bucket so both splits keep the same mix.
Tune thresholds/rules on dev only; report on test.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def count_bucket(n: int) -> str:
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6+"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path,
                        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--output", type=Path, default=Path("normalized_gold_v1/real_dev_test_split.json"))
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; the split must stay fixed once created")

    items = json.loads(args.annotations.read_text(encoding="utf-8"))
    strata: dict[str, list[str]] = defaultdict(list)
    for item in items:
        key = Path(str(item["image_filename"])).stem
        language = str((item.get("prescription_questions") or {}).get("primary_language"))
        strata[f"{language}|{count_bucket(len(item.get('medications') or []))}"].append(key)

    rng = random.Random(args.seed)
    fraction = args.dev_size / len(items)
    dev: list[str] = []
    remainders: list[tuple[float, str]] = []
    for name in sorted(strata):
        keys = sorted(strata[name])
        rng.shuffle(keys)
        exact = len(keys) * fraction
        take = int(exact)
        dev.extend(keys[:take])
        remainders.extend((exact - take + rng.random() * 1e-6, k) for k in keys[take:take + 1])
    # Largest-remainder top-up so dev has exactly --dev-size images.
    for _, key in sorted(remainders, reverse=True)[: args.dev_size - len(dev)]:
        dev.append(key)
    dev_set = set(dev)
    test = sorted(k for keys in strata.values() for k in keys if k not in dev_set)
    args.output.write_text(json.dumps({
        "seed": args.seed, "stratified_by": "primary_language x medication_count_bucket",
        "dev": sorted(dev), "test": test,
    }, indent=1) + "\n", encoding="utf-8")
    print(f"dev={len(dev)} test={len(test)} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
