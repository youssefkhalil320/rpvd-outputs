#!/usr/bin/env python3
"""Doctor's Handwritten Prescription BD: zero-shot readings of the word crops (1 greedy + N sampled, as in the
prescription pipeline). Rows: {key, split, image, gold, generic, greedy, samples}. Resumes by key.
Splits are the dataset's own: Training (3,120), Validation (780), Testing (780)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path("data/public/bd_prescription/bd")
SPLITS = {"train": "Training/training", "val": "Validation/validation", "test": "Testing/testing"}
PROMPT = ("This image is a single handwritten word cropped from a doctor's prescription in Bangladesh. "
          "The word is the brand name of a medicine. Transcribe the word exactly as it is written. "
          "Answer with the word only.")


def records(split: str) -> list[dict]:
    base = ROOT / SPLITS[split]
    rows = list(csv.DictReader((base.parent / f"{base.name}_labels.csv").open()))
    return [{"key": f"{split}/{r['IMAGE']}", "split": split, "image": str(base.parent / f"{base.name}_words" / r["IMAGE"]),
             "gold": r["MEDICINE_NAME"], "generic": r["GENERIC_NAME"]} for r in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = [r for i, r in enumerate(records(args.split)) if i % args.num_shards == args.shard_index]
    done = {json.loads(l)["key"] for l in args.output.open() if l.strip()} if args.output.exists() else set()
    rows = [r for r in rows if r["key"] not in done]
    print(f"{args.split}: {len(rows)} pending", flush=True)
    extra = {"min_pixels": 256 * 28 * 28, "max_pixels": 1024 * 28 * 28} if "qwen" in args.model.lower() else {}
    processor = AutoProcessor.from_pretrained(args.model, **extra)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map="auto").eval()
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out:
        for r in rows:
            with Image.open(r["image"]) as source:
                image = source.convert("RGB")
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
            n0 = inputs["input_ids"].shape[1]
            dec = lambda g: [t.strip() for t in processor.batch_decode(g[:, n0:], skip_special_tokens=True)]
            with torch.inference_mode():
                greedy = dec(model.generate(**inputs, max_new_tokens=24, do_sample=False))[0]
                samples = dec(model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=args.temperature,
                                             top_p=1.0, top_k=0, num_return_sequences=args.n))
            out.write(json.dumps({**r, "greedy": greedy, "samples": samples}, ensure_ascii=False) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
