#!/usr/bin/env python3
"""Split the real normalized-gold images into train / dev / test (v2).

The v1 dev split (300 images) is kept unchanged so earlier dev tuning stays valid.
The v1 test split (1,700 images) is divided into train and a smaller held-out test.

Leakage controls:
  * Near-duplicate photos (dHash Hamming distance <= --dhash-threshold) and images whose
    gold medication-name sets overlap heavily (Jaccard >= --jaccard-threshold, >= 2 meds each)
    are grouped; a group never spans splits.
  * Groups that touch dev are excluded from both train and test.
  * Images listed in --force-train (synthetic handwriting writers, sources of the search
    engine's manual cases) are never placed in test.
Test groups are drawn stratified by primary language x medication-count bucket.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps


def count_bucket(n: int) -> str:
    return "1" if n <= 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6+"


def norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9]", " ", (text or "").upper())).strip()


def dhash(path: str) -> int:
    image = ImageOps.exif_transpose(Image.open(path)).convert("L").resize((17, 16), Image.LANCZOS)
    pixels = list(image.getdata())
    bits = 0
    for row in range(16):
        for col in range(16):
            bits = (bits << 1) | (pixels[row * 17 + col] > pixels[row * 17 + col + 1])
    return bits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path,
                        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("images"))
    parser.add_argument("--v1-split", type=Path, default=Path("normalized_gold_v1/real_dev_test_split.json"))
    parser.add_argument("--force-train", type=Path, default=Path("normalized_gold_v1/split_v2_force_train.json"))
    parser.add_argument("--output", type=Path, default=Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    parser.add_argument("--test-size", type=int, default=700)
    parser.add_argument("--dhash-threshold", type=int, default=20)
    parser.add_argument("--jaccard-threshold", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; the split must stay fixed once created")

    items = {Path(str(item["image_filename"])).stem: item
             for item in json.loads(args.annotations.read_text(encoding="utf-8"))}
    v1 = json.loads(args.v1_split.read_text(encoding="utf-8"))
    dev, pool = set(v1["dev"]), set(v1["test"])
    force = set(json.loads(args.force_train.read_text(encoding="utf-8"))["images"])

    keys = sorted(items)
    paths = [str(args.images_dir / Path(str(items[k]["image_filename"])).name) for k in keys]
    with ProcessPoolExecutor(8) as pool_ex:
        hashes = dict(zip(keys, pool_ex.map(dhash, paths, chunksize=20)))
    names = {k: {norm(m.get("medication_name")) for m in items[k].get("medications") or []
                 if m.get("medication_name")} for k in keys}

    parent = {k: k for k in keys}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    links = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            distance = bin(hashes[a] ^ hashes[b]).count("1")
            union = names[a] | names[b]
            jaccard = len(names[a] & names[b]) / len(union) if union else 0.0
            near_photo = distance <= args.dhash_threshold
            same_meds = len(names[a]) >= 2 and len(names[b]) >= 2 and jaccard >= args.jaccard_threshold
            if near_photo or same_meds:
                parent[find(a)] = find(b)
                links.append({"a": a, "b": b, "dhash": distance, "jaccard": round(jaccard, 3),
                              "reason": "near_photo" if near_photo else "same_medications"})
    groups: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)

    excluded, train, candidates = [], [], []
    for members in groups.values():
        outside_dev = [k for k in members if k in pool]
        if not outside_dev:
            continue
        if any(k in dev for k in members):
            excluded.extend(outside_dev)
        elif any(k in force for k in members):
            train.extend(outside_dev)
        else:
            candidates.append(sorted(outside_dev))

    def stratum(k: str) -> str:
        language = str((items[k].get("prescription_questions") or {}).get("primary_language"))
        return f"{language}|{count_bucket(len(items[k].get('medications') or []))}"

    strata: dict[str, list[list[str]]] = defaultdict(list)
    for members in candidates:
        strata[stratum(members[0])].append(members)
    available = sum(len(m) for m in candidates)
    fraction = args.test_size / available
    rng = random.Random(args.seed)
    test: list[str] = []
    leftovers: list[list[str]] = []
    for name in sorted(strata):
        bucket = sorted(strata[name])
        rng.shuffle(bucket)
        quota, taken = int(sum(len(m) for m in bucket) * fraction), 0
        for members in bucket:
            if taken + len(members) <= quota:
                test.extend(members)
                taken += len(members)
            else:
                leftovers.append(members)
    rng.shuffle(leftovers)
    for members in leftovers:
        if len(test) + len(members) <= args.test_size:
            test.extend(members)
        else:
            train.extend(members)

    split = {
        "seed": args.seed,
        "version": 2,
        "derived_from": str(args.v1_split),
        "stratified_by": "primary_language x medication_count_bucket (test drawn from v1 test)",
        "grouping": {"dhash_threshold": args.dhash_threshold, "jaccard_threshold": args.jaccard_threshold,
                     "links": links},
        "dev_members_in_force_train_list": sorted(dev & force),
        "train": sorted(train), "dev": sorted(dev), "test": sorted(test), "excluded": sorted(excluded),
    }
    assert not (set(train) & set(test)) and not ((set(train) | set(test)) & dev)
    assert not (set(test) & force)
    args.output.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    print(f"train={len(train)} dev={len(dev)} test={len(test)} excluded={len(excluded)} "
          f"links={len(links)} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
