#!/usr/bin/env python3
"""IEHHR zero-shot readings: 1 greedy + N sampled per record (record image = numbered stacked lines).
Rows: {key, split, greedy, samples}. Resumes by key."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from iehhr_data import PROMPT, record_image, split_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    recs = [r for i, r in enumerate(split_records(args.split)) if i % args.num_shards == args.shard_index]
    if args.limit:
        recs = recs[:args.limit]
    done = {json.loads(l)["key"] for l in args.output.open() if l.strip()} if args.output.exists() else set()
    recs = [r for r in recs if r["key"] not in done]
    print(f"{args.split}: {len(recs)} pending", flush=True)
    extra = {"min_pixels": 256 * 28 * 28, "max_pixels": 2048 * 28 * 28} if "qwen" in args.model.lower() else {}
    processor = AutoProcessor.from_pretrained(args.model, **extra)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map="auto").eval()
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out:
        for r in recs:
            image = record_image(r["lines"])
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
            n0 = inputs["input_ids"].shape[1]
            dec = lambda g: [t.strip() for t in processor.batch_decode(g[:, n0:], skip_special_tokens=True)]
            with torch.inference_mode():
                greedy = dec(model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                            repetition_penalty=1.05))[0]
                samples = dec(model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                                             temperature=args.temperature, top_p=1.0, top_k=0, num_return_sequences=args.n))
            out.write(json.dumps({"key": r["key"], "split": args.split, "greedy": greedy, "samples": samples},
                                 ensure_ascii=False) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
