#!/usr/bin/env python3
"""Unlabeled pools v2 from the unlabelled page folders (--source-root/filtered_images and --source-root/channel_photos).

An image is dropped when it is a near-duplicate photo (dHash Hamming distance <= --gold-threshold, the
threshold the v2 split uses) of any of the 2,000 gold images or of unlabeled_pool_v1, or unreadable.
Within the new images, near-duplicates (<= --self-threshold) are collapsed to one image, keeping
filtered_images first and then the lowest photo id. Writes one JSON list of paths per source and a
report. Only *.jpg files are read.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from make_real_split_v2 import dhash


def safe_dhash(path: str) -> int | None:
    try:
        return dhash(path)
    except Exception:
        return None


def to_bytes(hashes: list[int]) -> np.ndarray:
    return np.array([list(h.to_bytes(32, "big")) for h in hashes], dtype=np.uint8)


def min_distance(query: np.ndarray, ref: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = np.empty(len(query), dtype=np.int32)
    for start in range(0, len(query), chunk):
        xor = np.bitwise_xor(query[start:start + chunk, None, :], ref[None, :, :])
        out[start:start + chunk] = np.unpackbits(xor, axis=2).sum(axis=2).min(axis=1)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True, help="folder holding the unlabelled pages (not released)")
    parser.add_argument("--annotations", type=Path, default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("images"))
    parser.add_argument("--pool-v1", type=Path, default=Path("normalized_gold_v1/unlabeled_pool_v1.json"))
    parser.add_argument("--outdir", type=Path, default=Path("normalized_gold_v1"))
    parser.add_argument("--gold-threshold", type=int, default=20)
    parser.add_argument("--self-threshold", type=int, default=12)
    args = parser.parse_args()

    gold = [str(args.images_dir / Path(str(item["image_filename"])).name)
            for item in json.loads(args.annotations.read_text(encoding="utf-8"))]
    pool_v1 = json.loads(args.pool_v1.read_text())
    sources = {"filtered": sorted(map(str, (args.source_root / "filtered_images").glob("*.jpg"))),
               "channel": sorted(map(str, (args.source_root / "channel_photos").glob("*.jpg")),
                                  key=lambda p: int(Path(p).stem.rsplit("_id", 1)[-1]))}
    new = sources["filtered"] + sources["channel"]
    with ProcessPoolExecutor(32) as ex:
        ref_hashes = list(ex.map(safe_dhash, gold + pool_v1, chunksize=64))
        new_hashes = list(ex.map(safe_dhash, new, chunksize=64))
    ref = to_bytes([h for h in ref_hashes if h is not None])
    readable = [i for i, h in enumerate(new_hashes) if h is not None]
    near_ref = min_distance(to_bytes([new_hashes[i] for i in readable]), ref) <= args.gold_threshold
    candidates = [i for i, near in zip(readable, near_ref) if not near]

    # Within-set near-duplicates: 16 bands of 16 bits find every pair within 15 bits (pigeonhole).
    parent = {i: i for i in candidates}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bands = defaultdict(list)
    for i in candidates:
        for b in range(16):
            bands[(b, (new_hashes[i] >> (16 * b)) & 0xFFFF)].append(i)
    for members in bands.values():
        for x, i in enumerate(members):
            for j in members[x + 1:]:
                if find(i) != find(j) and bin(new_hashes[i] ^ new_hashes[j]).count("1") <= args.self_threshold:
                    a, b = sorted((find(i), find(j)))
                    parent[b] = a  # lower index = filtered first, then lower photo id
    kept = sorted({find(i) for i in candidates})
    report = {"unreadable": len(new) - len(readable), "near_gold_or_pool_v1": int(near_ref.sum()),
              "within_set_duplicates": len(candidates) - len(kept)}
    n_filtered = len(sources["filtered"])
    for name, chosen in (("filtered", [new[i] for i in kept if i < n_filtered]),
                         ("channel", [new[i] for i in kept if i >= n_filtered])):
        (args.outdir / f"unlabeled_pool_{name}_v2.json").write_text(json.dumps(chosen, indent=0))
        report[name] = {"images": len(sources[name]), "kept": len(chosen)}
    (args.outdir / "unlabeled_pool_v2_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
