#!/usr/bin/env python3
"""Zero-shot full-text prediction on real prescriptions for any Hugging Face image-text-to-text model.

Same prompt, greedy decoding and output rows as predict_normalized_gold_gemma3.py, so the files score
with evaluate_real_fields_from_fulltext.py unchanged. Differences: any architecture loadable by
AutoModelForImageTextToText (sharded over all visible GPUs with device_map="auto"), the raw response
is saved even when parsing fails, <think>...</think> blocks are removed before parsing, and thinking
is disabled in chat templates that support it. Resumes by skipping keys already in --output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from predict_normalized_gold_gemma3 import load_records
from qwen3vl_extract_synthpres import extract_fulltext_object
from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
SPECIAL_RE = re.compile(r"<\|?[A-Za-z_]+\|?>|<eos>|<pad>|<end_of_turn>")
THINK_END = ("<channel|>", "</think>")  # Gemma 4 thought channel / Qwen-style think block


def split_thinking(full: str) -> tuple[str, str, bool]:
    """(answer, thinking, closed): the answer is the text after the last end-of-thinking marker.
    No marker at all = the thinking never closed (overrun), so there is no answer."""
    cut = max((full.rfind(m), m) for m in THINK_END)
    if cut[0] < 0:
        return "", full, False
    answer = full[cut[0] + len(cut[1]):]
    return SPECIAL_RE.sub("", answer).strip(), full[:cut[0]], True


class _Done(Exception):
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--annotations", type=Path, default=Path("normalized_gold_v1/test_v2_annotations.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--thinking", action="store_true",
                        help="Thinking mode on, with the checkpoint's own sampling settings (generation_config), "
                             "one reading per page, torch seed --seed reset before every page")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp8-dequantize", action="store_true",
                        help="Load an FP8 checkpoint as bf16 (MI210 has no FP8 kernels)")
    parser.add_argument("--gpu-memory-gib", type=int, default=0,
                        help="Cap weights per GPU (GiB); the rest goes to CPU (--cpu-memory-gib)")
    parser.add_argument("--cpu-memory-gib", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1, help="Split images across parallel jobs")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--also-done", type=Path, action="append", default=[],
                        help="Other prediction files whose keys count as done (e.g. the unsharded run)")
    args = parser.parse_args()

    records = load_records(args.annotations.resolve())
    if args.limit > 0:
        records = records[:args.limit]
    records = [r for i, r in enumerate(records) if i % args.num_shards == args.shard_index]
    done = set()
    for path in [args.output, *args.also_done]:
        if path.exists():
            done |= {json.loads(line)["key"] for line in path.open(encoding="utf-8") if line.strip()}
    pending = [r for r in records if r["key"] not in done]
    print(f"{args.model}: images {len(records)} | done {len(done)} | pending {len(pending)}", flush=True)
    if not pending:
        return 0

    processor = AutoProcessor.from_pretrained(args.model)
    load_kwargs = {}
    if args.fp8_dequantize:
        from transformers import AutoConfig, FineGrainedFP8Config

        quant = dict(AutoConfig.from_pretrained(args.model).quantization_config)
        quant.pop("quant_method", None)
        load_kwargs["quantization_config"] = FineGrainedFP8Config(**{**quant, "dequantize": True})
    if args.gpu_memory_gib:
        load_kwargs["max_memory"] = {i: f"{args.gpu_memory_gib}GiB" for i in range(torch.cuda.device_count())}
        if args.cpu_memory_gib:
            load_kwargs["max_memory"]["cpu"] = f"{args.cpu_memory_gib}GiB"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa", **load_kwargs).eval()
    print(f"Loaded on {sorted({str(p.device) for p in model.parameters()})}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for record in tqdm(pending, desc=args.model.split("/")[-1], unit="image", mininterval=30):
            annotation = record["annotation"]
            row = {"key": record["key"], "image_filename": annotation.get("image_filename"),
                   "image": str(record["image"]), "full_text": [],
                   "gold_medications": annotation.get("medications", []),
                   "raw_response": "", "error": "", "seconds": 0.0}
            started = time.time()
            try:
                with Image.open(record["image"]) as source:
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": source.convert("RGB")},
                        {"type": "text", "text": FULLTEXT_PROMPT}]}]
                    inputs = processor.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                        return_tensors="pt", enable_thinking=args.thinking)
                inputs = inputs.to(model.device)
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
                with torch.inference_mode():
                    if args.thinking:
                        torch.manual_seed(args.seed)
                        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens)  # generation_config sampling
                    else:
                        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                if args.thinking:
                    new = generated[:, inputs["input_ids"].shape[1]:]
                    full = processor.batch_decode(new, skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False)[0]
                    answer, thinking, closed = split_thinking(full)
                    row.update(thinking=thinking, generated_tokens=int(new.shape[1]),
                               overrun=bool(not closed or new.shape[1] >= args.max_new_tokens and not answer))
                    row["raw_response"] = answer
                    parsed = extract_fulltext_object(answer)
                    row["full_text"] = [m["full_text"] for m in parsed["medicines"]]
                    raise _Done
                raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                             skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)[0].strip()
                row["raw_response"] = raw
                parsed = extract_fulltext_object(THINK_RE.sub("", raw).strip())
                row["full_text"] = [m["full_text"] for m in parsed["medicines"]]
            except _Done:
                pass
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                print(f"\n{record['key']}: {row['error'][:200]}", file=sys.stderr, flush=True)
            row["seconds"] = round(time.time() - started, 2)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
