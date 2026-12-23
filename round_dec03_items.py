#!/usr/bin/env python3
"""Verifier items for the cheap9 dev/test slots (round_dec03 S3 and S4).

items : one item per slot with verify_slots.build_options (asserted identical to the saved cheap9 verifier
        options, so new probabilities can be averaged / merged position by position), raw_spellings, target -1.
        Also writes ground_{split}.json (pages with the slots' raw readings) for ground_names.py --mode line.
crops : attaches padded line crops (build_crop_items.match / save_crop) from boxes_{split}_s*.jsonl.
split : splits an items file into N part files for parallel eval-only jobs.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

from verify_slots import build_options

O = Path("outputs/round_dec03/items")
load = lambda p: [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]


def items():
    O.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        saved = {(r["key"], r["slot"]): r["options"] for f in sorted(glob.glob(f"outputs/cheap9/verifier/{split}_s*.jsonl")) for r in load(f)}
        out, pages, mismatch = [], [], 0
        for page in load(f"outputs/cheap9/{split}_slots_vt.jsonl"):
            raws = []
            for i, s in enumerate(page["slots"]):
                raw, options = build_options(s, page["key"], i)
                mismatch += saved.get((page["key"], i)) != options
                out.append({"key": page["key"], "image": f"images/{page['image_filename']}", "slot": i, "raw": raw,
                            "options": options, "target": -1, "support_n": s["features"]["support_n"],
                            "raw_spellings": Counter(s.get("raw_lines") or [raw]).most_common(), "crop": None})
                raws.append(raw)
            pages.append({"key": page["key"], "image": f"images/{page['image_filename']}", "names": list(dict.fromkeys(raws))})
        assert mismatch == 0, f"{split}: {mismatch} slots whose options differ from the saved cheap9 verifier"
        (O / f"items_{split}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
        (O / f"ground_{split}.json").write_text(json.dumps(pages, ensure_ascii=False))
        print(split, len(out), "items", len(pages), "pages; options identical to cheap9 verifier")


def crops():
    from build_crop_items import load_boxes, match, save_crop
    for split in ("dev", "test"):
        boxes = load_boxes(str(O / f"boxes_{split}_s*.jsonl"))
        out, st = [], Counter()
        for it in load(O / f"items_{split}.jsonl"):
            box = match(it["raw"].upper(), boxes.get(it["key"], []))
            it["crop"] = save_crop(it["image"], box, O / "crops" / split / f"{it['key']}_{it['slot']}.jpg") if box else None
            st["crop" if it["crop"] else "no_crop"] += 1
            out.append(it)
        (O / f"crop_items_{split}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
        print(split, dict(st))


def split(path, n):
    rows = Path(path).read_text().splitlines()
    for i in range(n):
        Path(f"{path[:-6]}_part{i}.jsonl").write_text("".join(r + "\n" for r in rows[i::n]))


if __name__ == "__main__":
    {"items": items, "crops": crops}.get(sys.argv[1], lambda: split(sys.argv[2], int(sys.argv[3])))()
