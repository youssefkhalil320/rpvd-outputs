#!/usr/bin/env python3
"""Per-page latency of the reading stages on one GPU (HF generate, bf16, no serving optimisations).

On --pages test pages (after 2 warm-up pages) it times, per page:
  * greedy reading alone;
  * k extra samples (T=1.0) in one batched generate() call, for each k in --ks;
  * the trained verifier: one forward pass per slot of that page (slots from --slots), as verify_slots.run does.
With --warm, each page is run twice and the second run is timed (excludes MIOpen's one-off kernel tuning for
each new image shape, which a deployed server pays only once).
Writes JSON with mean / median seconds per page for each stage and the mean slot count.
"""

from __future__ import annotations

import argparse
import json
import statistics
import string
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT
from verify_slots import NONE, PROMPT, build_options


def timed(fn) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def summary(xs: list[float]) -> dict:
    return {"mean_s": round(statistics.mean(xs), 2), "median_s": round(statistics.median(xs), 2)}


def main() -> int:
    from peft import PeftModel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/8b_crop_pl_v3_merged"))
    parser.add_argument("--adapter", type=Path, default=Path("outputs/8b_crop_pl_v3_grpo/dev_eval/seen_1960_adapter"))
    parser.add_argument("--verifier-base", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--verifier-adapter", default="outputs/verifier_8b_v1/dev_eval/epoch_2_adapter")
    parser.add_argument("--slots", type=Path, default=Path("outputs/cheap9/test_slots.jsonl"))
    parser.add_argument("--pages", type=int, default=30)
    parser.add_argument("--ks", default="8,16,32")
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    pages = [json.loads(l) for l in args.slots.read_text().splitlines() if l.strip()][:args.pages + 2]
    result: dict = {"pages": args.pages, "gpu": torch.cuda.get_device_name(0), "warm": args.warm}
    runs = 2 if args.warm else 1

    processor = AutoProcessor.from_pretrained(str(args.model))
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(args.model), dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload().eval()
    times = {"greedy": []} | {f"samples_{k}": [] for k in ks}
    for n, page in enumerate(pages):
        with Image.open(Path("images") / page["image_filename"]) as source:
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": source.convert("RGB")},
                                              {"type": "text", "text": FULLTEXT_PROMPT}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            for _ in range(runs):
                row = {"greedy": timed(lambda: model.generate(**inputs, max_new_tokens=256, do_sample=False))}
                for k in ks:
                    row[f"samples_{k}"] = timed(lambda: model.generate(
                        **inputs, max_new_tokens=256, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                        num_return_sequences=k))
        if n >= 2:
            for name, t in row.items():
                times[name].append(t)
        print(n, {k: round(v, 2) for k, v in row.items()}, flush=True)
    result["reader"] = {name: summary(xs) for name, xs in times.items()}
    del model
    torch.cuda.empty_cache()

    vproc = AutoProcessor.from_pretrained(args.verifier_base, min_pixels=256 * 28 * 28, max_pixels=2048 * 28 * 28)
    verifier = Qwen3VLForConditionalGeneration.from_pretrained(args.verifier_base, dtype=torch.bfloat16,
                                                               attn_implementation="sdpa").to("cuda")
    verifier = PeftModel.from_pretrained(verifier, args.verifier_adapter).merge_and_unload().eval()
    letters = string.ascii_uppercase
    vtimes, slots = [], []
    for n, page in enumerate(pages):
        with Image.open(Path("images") / page["image_filename"]) as source:
            image = source.convert("RGB")

        def run_page():
            for i, slot in enumerate(page["slots"]):
                raw, names = build_options(slot, page["key"], i)
                text = PROMPT.format(raw=raw, options="\n".join(
                    f"{letters[j]}. {NONE if o == 'NONE' else o}" for j, o in enumerate(names)))
                inputs = vproc.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
                verifier(**inputs)
        with torch.inference_mode():
            for _ in range(runs):
                t = timed(run_page)
        if n >= 2:
            vtimes.append(t); slots.append(len(page["slots"]))
        print("verifier", n, len(page["slots"]), round(t, 2), flush=True)
    result["verifier"] = summary(vtimes) | {"mean_slots": round(statistics.mean(slots), 1)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
