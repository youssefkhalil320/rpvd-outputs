#!/usr/bin/env python3
"""Multi-view reading, step 2: cut a zoomed crop for every gold-free detected line box (ground_names --mode free) on
dev/test pages, padded like the training crops (8% box height + 3% page width, clamped). Writes the crop images, a
JSON list of crop paths per split (for sample_n_answers --images-json), and a map crop key -> page key, box index,
box (pixels) and the detector's own reading."""
import glob, json
from pathlib import Path
from PIL import Image, ImageOps
for split in ("dev", "test"):
    out = Path(f"outputs/multiview/crops/{split}"); out.mkdir(parents=True, exist_ok=True)
    paths, mapping = [], {}
    for f in sorted(glob.glob(f"outputs/multiview/detect_{split}_s*.jsonl")):
        for r in map(json.loads, open(f)):
            if not r["boxes"]:
                continue
            with Image.open(r["image"]) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
            w, h = image.size
            for j, b in enumerate(r["boxes"]):
                x1, y1, x2, y2 = b["bbox"]
                py, px = 0.08 * (y2 - y1) + 4, 0.03 * w
                l, t, rr, bb = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
                if rr - l < 8 or bb - t < 8:
                    continue
                key = f"{r['key']}__box{j}"
                p = out / f"{key}.jpg"
                image.crop((l, t, rr, bb)).save(p, quality=92)
                paths.append(str(p))
                mapping[key] = {"page": r["key"], "box": j, "bbox": b["bbox"], "detector_reading": b["name"]}
    json.dump(paths, open(f"outputs/multiview/crops_{split}.json", "w"))
    json.dump(mapping, open(f"outputs/multiview/crop_map_{split}.json", "w"))
    print(split, len(paths), "crops")
