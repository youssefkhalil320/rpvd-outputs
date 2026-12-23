#!/usr/bin/env python3
"""Line-crop training items for the reader (crop-trained reader experiment).

For every gold medication on TRAIN pages, its line box comes from ground_names.py --mode line run with the
page's gold names (outputs/grounding/all_line_8B_s*.jsonl). A box is matched to a medication by canonical name;
unmatched or degenerate boxes are skipped. The crop (padded 8% of box height + 3% of page width, clamped) becomes
a one-line training page whose target is that medication's gold line (NAME DOSE FORM), used with
train_qwen3vl_2b_fulltext.py --extra-train-jsonl (same prompt as full pages). Train pages only: dev/test boxes are
never used for training.
"""
import argparse, glob, json
from pathlib import Path
from PIL import Image, ImageOps
import evaluate_real_fields_from_fulltext as ev
ev.NAME_MATCH = "canonical"
from evaluate_real_fields_from_fulltext import name_key
from train_qwen3vl_2b_fulltext import real_target_line

parser = argparse.ArgumentParser()
parser.add_argument("--annotations", default="normalized_gold_v1/merged_normalized_gold_annotations.json",
                    help="Gold for the crop targets (e.g. normalized_gold_v3_corrected); boxes are matched by the ORIGINAL name")
parser.add_argument("--output", default="data/line_crops_train.jsonl")
args = parser.parse_args()
split = json.load(open("normalized_gold_v1/real_train_dev_test_split_v2.json"))
train = set(split["train"])
ann = {Path(a["image_filename"]).stem: a for a in json.load(open(args.annotations))}
out_dir = Path("outputs/line_crops/train"); out_dir.mkdir(parents=True, exist_ok=True)
items, stats = [], {"pages": 0, "meds": 0, "crops": 0}
for f in sorted(glob.glob("outputs/grounding/all_line_8B_s*.jsonl")):
    for r in map(json.loads, open(f)):
        if r["key"] not in train:
            continue
        stats["pages"] += 1
        meds = [m for m in ann[r["key"]].get("medications") or [] if m.get("medication_name")]
        stats["meds"] += len(meds)
        boxes = {name_key(b["name"]): b["bbox"] for b in r["boxes"]}
        image = None
        for i, m in enumerate(meds):
            box = boxes.get(name_key(m.get("medication_name_original") or m["medication_name"]))
            if not box:
                continue
            if image is None:
                with Image.open(r["image"]) as src:
                    image = ImageOps.exif_transpose(src).convert("RGB")
            w, h = image.size
            x1, y1, x2, y2 = box
            py, px = 0.08 * (y2 - y1) + 4, 0.03 * w
            l, t, rr, b = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
            if rr - l < 8 or b - t < 8:
                continue
            path = out_dir / f"{r['key']}_{i}.jpg"
            image.crop((l, t, rr, b)).save(path, quality=92)
            items.append({"key": f"crop_{r['key']}_{i}", "image": str(path), "full_text": [real_target_line(m)]})
            stats["crops"] += 1
Path(args.output).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
print(stats, "->", args.output)
