#!/usr/bin/env python3
"""Attach zoomed line crops to verifier items (two-image verifier: page + crop of the slot's line).

Boxes come from ground_names.py --mode line run on each page's slot readings (the system's own readings,
never gold names, so test time works the same way). A slot reading is matched to the returned box whose name
is the same string, else the closest name within normalised edit distance 0.3; no match = no crop.
Crops are padded (8% of the box height vertically, 3% of the page width horizontally) and saved as JPEG.
Writes <set>_items.jsonl: the verifier items with "crop" (path or null). Test items are built here from the
test slots with verify_slots.build_options (target = -1, unknown).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

from PIL import Image, ImageOps
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from verify_slots import build_options


def load_boxes(pattern: str) -> dict[str, list[dict]]:
    return {r["key"]: r["boxes"] for f in sorted(glob.glob(pattern)) for r in map(json.loads, open(f))}


def match(reading: str, boxes: list[dict]):
    names = [b["name"].upper() for b in boxes]
    if not names:
        return None
    if reading in names:
        return boxes[names.index(reading)]["bbox"]
    best = process.extractOne(reading, names, scorer=Levenshtein.normalized_distance)
    return boxes[best[2]]["bbox"] if best and best[1] <= 0.3 else None


def save_crop(image_path: str, box, out: Path) -> str | None:
    """Padded crop clamped to the image; None when the box lies (almost) outside the image."""
    if not out.exists():
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        w, h = image.size
        x1, y1, x2, y2 = box
        pad_y, pad_x = 0.08 * (y2 - y1) + 4, 0.03 * w
        left, top = max(0.0, x1 - pad_x), max(0.0, y1 - pad_y)
        right, bottom = min(float(w), x2 + pad_x), min(float(h), y2 + pad_y)
        if right - left < 8 or bottom - top < 8:
            return None
        out.parent.mkdir(parents=True, exist_ok=True)
        image.crop((left, top, right, bottom)).save(out, quality=92)
    return str(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=Path("outputs/crop_verifier"))
    args = parser.parse_args()
    crops = args.outdir / "crops"
    sets = {"train": [json.loads(l) for l in open("outputs/verifier_data/train.jsonl")],
            "dev": [json.loads(l) for l in open("outputs/verifier_data/dev.jsonl")], "test": []}
    for line in open("outputs/slot_vote/8b_rl_lexv3c10/test_slots.jsonl"):
        page = json.loads(line)
        for i, slot in enumerate(page["slots"]):
            raw, options = build_options(slot, page["key"], i)
            sets["test"].append({"key": page["key"], "image": f"images/{page['image_filename']}", "slot": i, "raw": raw,
                                 "options": options, "target": -1, "support_n": slot["features"]["support_n"]})
    for name, items in sets.items():
        boxes = load_boxes(str(args.outdir / f"boxes_{name}_s*.jsonl"))
        stats = collections.Counter()
        for item in items:
            box = match(item["raw"].upper(), boxes.get(item["key"], []))
            item["crop"] = save_crop(item["image"], box, crops / name / f"{item['key']}_{item['slot']}.jpg") if box else None
            stats["with_crop" if item["crop"] else "no_crop"] += 1
            if item["support_n"] >= 4:
                stats["support4_with_crop" if item["crop"] else "support4_no_crop"] += 1
        (args.outdir / f"{name}_items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        print(name, len(items), dict(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
