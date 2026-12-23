#!/usr/bin/env python3
"""Generate a greedy answer and N sampled answers per real image (for best-of-N SFT and voting).

Rows: {key, image_filename, gold_medications, greedy, samples[]} — raw model texts. Resumes by key.
--model is a full model directory (e.g. a merged SFT model, which also holds the processor);
--adapter optionally adds a PEFT adapter on top (e.g. a GRPO checkpoint).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT, load_real_split


def view(image: Image.Image, name: str) -> Image.Image:
    """Test-time image views for sampling diversity from the pixels (--tta)."""
    if name == "orig":
        return image
    if name == "contrast":  # stretch ink against paper, then sharpen strokes
        return ImageEnhance.Sharpness(ImageOps.autocontrast(image, cutoff=2)).enhance(2.0)
    if name == "rotate":  # small tilt, white fill
        return image.rotate(2, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    if name == "gray":
        return ImageOps.equalize(ImageOps.grayscale(image)).convert("RGB")
    raise ValueError(f"unknown view {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--processor", type=Path, help="Processor directory (default: --model)")
    parser.add_argument("--split", choices=("train", "dev", "test"))
    parser.add_argument("--images-json", type=Path, help="JSON list of unlabeled image paths (instead of --split)")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--split-file", type=Path,
                        default=Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    parser.add_argument("--annotations", type=Path,
                        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tta", default="orig",
                        help="comma-separated image views (orig, contrast, rotate, gray); the --n samples are split "
                             "evenly across views in this order; the greedy answer always reads the original image")
    parser.add_argument("--batch", type=int, default=0,
                        help="Samples per generate() call (0 = all --n at once); use for large --n (pass@k)")
    args = parser.parse_args()

    if args.images_json:
        records = [{"key": Path(p).stem, "image": Path(p), "image_filename": Path(p).name, "gold_medications": []}
                   for p in json.loads(args.images_json.read_text())]
    else:
        records = load_real_split(args.annotations, args.split_file, args.split)
    records = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_index]
    done = set()
    if args.output.exists():
        done = {json.loads(line)["key"] for line in args.output.open() if line.strip()}
    pending = [r for r in records if r["key"] not in done]
    print(f"{args.split or args.images_json}: {len(records)} images, {len(pending)} pending", flush=True)
    processor = AutoProcessor.from_pretrained(str(args.processor or args.model))
    model = AutoModelForImageTextToText.from_pretrained(  # any VLM (zero-shot readers of other families too)
        str(args.model), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model.eval()
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        views = args.tta.split(",")
        counts = [args.n // len(views) + (1 if i < args.n % len(views) else 0) for i in range(len(views))]
        for record in pending:
            with Image.open(record["image"]) as source:
                image = source.convert("RGB")

            def encode(img):
                inputs = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": img},
                                                  {"type": "text", "text": FULLTEXT_PROMPT}]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                    enable_thinking=False,
                ).to(model.device)
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
                return inputs

            def decode(generated, length):
                return [t.strip() for t in processor.batch_decode(
                    generated[:, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]

            original = encode(image)
            with torch.inference_mode():
                greedy = decode(model.generate(**original, max_new_tokens=args.max_new_tokens, do_sample=False),
                                original["input_ids"].shape[1])[0]
                samples, step = [], args.batch or args.n
                for name, count in zip(views, counts):
                    inputs = original if name == "orig" else encode(view(image, name))
                    got = []
                    while len(got) < count:
                        got += decode(model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature,
                            top_p=1.0, top_k=0, num_return_sequences=min(step, count - len(got))),
                            inputs["input_ids"].shape[1])
                    samples += got
            output.write(json.dumps({"key": record["key"], "image_filename": record["image_filename"],
                                     "gold_medications": record["gold_medications"],
                                     "greedy": greedy, "samples": samples}, ensure_ascii=False) + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
