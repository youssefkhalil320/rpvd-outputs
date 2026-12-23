#!/usr/bin/env python3
"""Locate medicine names on prescription pages with Qwen3-VL grounding.

mode `gold`: the model is told the page's gold drug names and returns one box per name (auto-labelling
             detection data from gold transcriptions).
mode `line`: like `gold`, but each box covers the whole prescription line (name + strength + form), the
             convention of the human boxes.
mode `free`: the model is asked for every handwritten medicine name, with no names given (VLM detection).
Boxes are returned by Qwen3-VL on a 0-1000 relative grid and converted to pixels of the input image.
`eval` compares predicted boxes with human LabelMe `name` rectangles (IoU matching): recall of human
boxes, precision of predicted boxes, mean IoU of matches.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GOLD_PROMPT = ("This is a handwritten medical prescription. It contains these medicine names (in any order, "
               "possibly misspelled by the doctor): {names}.\nLocate each medicine name in the image. Output a JSON "
               "list with one item per medicine: {{\"name\": <name from the list>, \"bbox_2d\": [x1, y1, x2, y2]}}. "
               "The box must tightly cover the handwritten medicine name word(s) only, not the dose or instructions.")
LINE_PROMPT = ("This is a handwritten medical prescription. It contains these medicines (in any order, possibly "
               "misspelled by the doctor): {names}.\nFor each medicine, locate its handwritten prescription line: one box "
               "covering the medicine name together with its strength and dosage form when they are written next to it "
               "(e.g. 'Augmentin 1g tab'), but not the Arabic instructions below it. Output a JSON list with one item per "
               "medicine: {{\"name\": <name from the list>, \"bbox_2d\": [x1, y1, x2, y2]}}.")
FREE_PROMPT = ("This is a handwritten medical prescription. Locate every handwritten medicine (drug) name in the image. "
               "Output a JSON list: {\"name\": <the name as you read it>, \"bbox_2d\": [x1, y1, x2, y2]}. Each box must "
               "tightly cover only the medicine name word(s), not doses, instructions, printed letterhead or Arabic text.")


def parse_boxes(text: str, width: int, height: int) -> list[dict]:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    boxes = []
    for item in items if isinstance(items, list) else []:
        b = item.get("bbox_2d") if isinstance(item, dict) else None
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
            continue
        x1, y1, x2, y2 = (b[0] / 1000 * width, b[1] / 1000 * height, b[2] / 1000 * width, b[3] / 1000 * height)
        if x2 > x1 and y2 > y1:
            boxes.append({"name": str(item.get("name", "")), "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]})
    return boxes


def run(args) -> int:
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pages = json.loads(args.pages.read_text())  # [{key, image, names}]
    pages = [p for i, p in enumerate(pages) if i % args.num_shards == args.shard_index]
    done = {json.loads(l)["key"] for l in args.output.read_text().splitlines()} if args.output.exists() else set()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    with args.output.open("a", encoding="utf-8") as out:
        for page in pages:
            if page["key"] in done:
                continue
            with Image.open(page["image"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            names = ", ".join(n.upper() for n in page["names"])
            prompt = {"gold": GOLD_PROMPT.format(names=names), "line": LINE_PROMPT.format(names=names), "free": FREE_PROMPT}[args.mode]
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            text = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            out.write(json.dumps({"key": page["key"], "image": page["image"], "size": image.size, "raw": text,
                                  "boxes": parse_boxes(text, *image.size)}, ensure_ascii=False) + "\n")
            out.flush()
    return 0


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate(args) -> int:
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    preds = {json.loads(l)["key"]: json.loads(l) for l in args.predictions.read_text().splitlines() if l.strip()}
    human = json.loads(args.pages.read_text())
    stats = {t: {"tp": 0, "pred": 0, "human": 0} for t in (0.3, 0.5)}
    ious = []
    for page in human:
        if page["key"] not in preds:
            continue
        h = page["human_boxes"]; p = [b["bbox"] for b in preds[page["key"]]["boxes"]]
        for t in stats:
            stats[t]["pred"] += len(p); stats[t]["human"] += len(h)
        if not h or not p:
            continue
        m = np.array([[iou(x, y) for y in p] for x in h])
        rows, cols = linear_sum_assignment(-m)
        for r, c in zip(rows, cols):
            for t in stats:
                stats[t]["tp"] += m[r, c] >= t
            if m[r, c] >= 0.3:
                ious.append(m[r, c])
    out = {f"iou{t}": {"recall_of_human_boxes": round(s["tp"] / max(s["human"], 1), 3),
                       "precision": round(s["tp"] / max(s["pred"], 1), 3), "human": s["human"], "pred": s["pred"]}
           for t, s in stats.items()}
    out["mean_iou_of_matches"] = round(float(np.mean(ious)), 3) if ious else 0.0
    out["pages"] = sum(1 for p in human if p["key"] in preds)
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pages", type=Path, required=True); r.add_argument("--output", type=Path, required=True)
    r.add_argument("--mode", choices=("gold", "line", "free"), default="gold")
    r.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    r.add_argument("--num-shards", type=int, default=1); r.add_argument("--shard-index", type=int, default=0)
    r.add_argument("--max-new-tokens", type=int, default=600)
    e = sub.add_parser("eval")
    e.add_argument("--pages", type=Path, required=True); e.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    return run(args) if args.cmd == "run" else evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
