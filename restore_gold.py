#!/usr/bin/env python3
"""Put the gold annotations back into the released model outputs.

The released outputs (outputs/) contain only model readings, slots, verifier scores and predictions. Two
gold-derived fields were removed before release, file by file, as listed in outputs/GOLD_STRIPPED.json:
  * gold_medications   - the page's gold drug lines (from the Rosheta annotations)
  * slots[].label      - whether a slot's name matches a gold drug (slot_vote.slot_label)
  * boxes[].name       - in outputs/grounding/: the gold drug name each line box was grounded for, released
                         as the index of that drug on its page (med_index)
Run prepare_data.py first, then this script; it restores all three in place from
normalized_gold_v1/merged_normalized_gold_annotations.json. Rows whose key is not a page (line-crop
readings) get no gold_medications, as before release they were never used for scoring.

Usage:  python restore_gold.py [--outputs outputs] [--check]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import evaluate_real_fields_from_fulltext as evaluator
import slot_vote

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    ap.add_argument("--check", action="store_true", help="only report what would be restored")
    args = ap.parse_args()

    evaluator.NAME_MATCH = "canonical"
    annotations = ROOT / "normalized_gold_v1/merged_normalized_gold_annotations.json"
    if not annotations.is_file():
        raise SystemExit("run prepare_data.py first")
    gold = {Path(a["image_filename"]).stem: a.get("medications") or []
            for a in json.loads(annotations.read_text(encoding="utf-8"))}
    manifest = json.loads((args.outputs / "GOLD_STRIPPED.json").read_text())

    done = {"files": 0, "gold_medications": 0, "slots.label": 0, "boxes.name": 0}
    for rel, removed in sorted(manifest.items()):
        path = args.outputs / rel
        if not path.is_file():
            continue
        rows = []
        for line in path.read_text(encoding="utf-8").split("\n"):  # not splitlines(): see slot_vote.load_pages
            if not line.strip():
                continue
            row = json.loads(line)
            meds = gold.get(row.get("key"))
            if meds is not None and "gold_medications" in removed:
                ordered = {}
                for k, v in row.items():
                    ordered[k] = v
                    if k == "image_filename":
                        ordered["gold_medications"] = meds
                ordered.setdefault("gold_medications", meds)
                row = ordered
                done["gold_medications"] += 1
            if meds is not None and "slots.label" in removed and isinstance(row.get("slots"), list):
                golds = slot_vote._golds(meds)
                for slot in row["slots"]:
                    if isinstance(slot, dict) and "text" in slot:
                        slot["label"] = slot_vote.slot_label(SimpleNamespace(text=slot["text"]), golds)
                        done["slots.label"] += 1
            if meds is not None and "boxes.name" in removed and isinstance(row.get("boxes"), list):
                boxes = []
                for box in row["boxes"]:
                    index = box.pop("med_index", None)
                    boxes.append({"name": meds[index].get("medication_name") or "" if index is not None else "", **box})
                    done["boxes.name"] += 1
                row["boxes"] = boxes
            rows.append(json.dumps(row, ensure_ascii=False))
        if not args.check:
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        done["files"] += 1
    print(("would restore " if args.check else "restored ") + json.dumps(done))


if __name__ == "__main__":
    main()
