#!/usr/bin/env python3
"""Turn a downloaded copy of the Rosheta dataset into the layout the code expects.

Input: the dataset folder as distributed by its authors (annotations.jsonl, split_v2.json, images/).
Output, relative to this repository:
  images/                                            symlinks (or copies) of the 2,000 page images
  normalized_gold_v1/merged_normalized_gold_annotations.json   all 2,000 pages, original gold
  normalized_gold_v1/dev_v2_annotations.json         the 300 development pages
  normalized_gold_v1/test_v2_annotations.json        the 700 test pages
  normalized_gold_v3_corrected/merged_normalized_gold_annotations.json
                                                     training labels: the original gold with the 102 train-page
                                                     drug names in data/train_name_normalization.csv mapped to the
                                                     registered product spelling (dev/test pages unchanged). The
                                                     readers' SFT and GRPO runs train on this file; every score is
                                                     computed against the original gold.
The split file in normalized_gold_v1/real_train_dev_test_split_v2.json ships with this repository and must
agree with the dataset's split_v2.json; the script checks this and checks the gold drug names against the
fingerprint of the annotations the paper used.

Usage:  python prepare_data.py --rosheta /path/to/rosheta [--copy]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import csv
import copy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# sha256 of the gold drug-name fingerprint (see fingerprint()) of the annotations used in the paper.
EXPECTED_FINGERPRINT = "7e5dc0051850ce8af5d683a84e332daabe50a741857c584a045c67e4178fddd6"


def fingerprint(records: list[dict]) -> str:
    rows = [[r["image_filename"], [m.get("medication_name") for m in r.get("medications") or []]] for r in records]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def stem(name: str) -> str:
    return Path(name).stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rosheta", type=Path, required=True, help="folder with annotations.jsonl, split_v2.json, images/")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking them")
    args = ap.parse_args()

    src = args.rosheta.resolve()
    rows = [json.loads(line) for line in (src / "annotations.jsonl").open(encoding="utf-8") if line.strip()]
    records = []
    for r in rows:
        name = Path(r["file_name"]).name
        records.append({
            "image_filename": name,
            "image_path": f"images/{name}",
            "diagnosis": r.get("diagnosis"),
            "medications": r.get("medications") or [],
            "prescription_questions": r.get("page_attributes") or {},
        })
    if len(records) != 2000:
        raise SystemExit(f"expected 2,000 pages, found {len(records)}")

    fp = fingerprint(records)
    if fp != EXPECTED_FINGERPRINT:
        raise SystemExit(f"gold fingerprint {fp} does not match the paper's annotations ({EXPECTED_FINGERPRINT}); "
                         "check the dataset version")

    split = json.loads((ROOT / "normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
    theirs = json.loads((src / "split_v2.json").read_text())
    for part in ("train", "dev", "test", "excluded"):
        if sorted(split[part]) != sorted(theirs[part]):
            raise SystemExit(f"split '{part}' differs from the dataset's split_v2.json")

    images = ROOT / "images"
    images.mkdir(exist_ok=True)
    for r in records:
        target, link = src / "images" / r["image_filename"], images / r["image_filename"]
        if not target.is_file():
            raise SystemExit(f"missing image {target}")
        if link.exists() or link.is_symlink():
            continue
        shutil.copy2(target, link) if args.copy else link.symlink_to(target)

    out = ROOT / "normalized_gold_v1"
    dump = lambda path, obj: path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    dump(out / "merged_normalized_gold_annotations.json", records)
    for part in ("dev", "test"):
        keys = set(split[part])
        dump(out / f"{part}_v2_annotations.json", [r for r in records if stem(r["image_filename"]) in keys])
    patch = list(csv.DictReader((ROOT / "data/train_name_normalization.csv").open(encoding="utf-8")))
    train_keys = set(split["train"])
    patched = copy.deepcopy(records)
    by_key = {stem(r["image_filename"]): r for r in patched}
    for row in patch:
        if row["key"] not in train_keys:
            raise SystemExit(f"patch row outside the train split: {row['key']}")
        med = by_key[row["key"]]["medications"][int(row["med_index"])]
        if med.get("medication_name") != row["original_name"]:
            raise SystemExit(f"patch row does not match the gold: {row}")
        med["medication_name_original"] = med["medication_name"]
        med["medication_name"] = row["normalized_name"]
    (ROOT / "normalized_gold_v3_corrected").mkdir(exist_ok=True)
    dump(ROOT / "normalized_gold_v3_corrected/merged_normalized_gold_annotations.json", patched)

    print(f"ok: 2,000 pages, fingerprint {fp[:12]}…, train/dev/test = "
          f"{len(split['train'])}/{len(split['dev'])}/{len(split['test'])}, images in {images}, {len(patch)} training names normalised")


if __name__ == "__main__":
    main()
