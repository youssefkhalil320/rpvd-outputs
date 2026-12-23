#!/usr/bin/env python3
"""Greedy full-text prediction for a Qwen3-VL model built as: base [+ merged adapter] [+ adapter].

Covers every training recipe in this repo: plain LoRA on the base model, ablations trained as a fresh
LoRA on top of a merged earlier adapter (--merge-adapter), and GRPO adapters on a merged SFT model
(--base-model pointing at that model directory). Rows match predict_normalized_gold_gemma3.py, with
the raw response always kept. Resumes by key.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from predict_normalized_gold_gemma3 import load_records
from qwen3vl_extract_synthpres import extract_fulltext_object
from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--merge-adapter", type=Path, help="Adapter merged into the base before --adapter")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--processor", required=True, help="Directory/model id holding the processor config")
    parser.add_argument("--annotations", type=Path, default=Path("normalized_gold_v1/test_v2_annotations.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    records = load_records(args.annotations.resolve())
    done = set()
    if args.output.exists():
        done = {json.loads(line)["key"] for line in args.output.open() if line.strip()}
    pending = [r for r in records if r["key"] not in done]
    print(f"{len(records)} images, {len(pending)} pending", flush=True)
    processor = AutoProcessor.from_pretrained(args.processor)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    from peft import PeftModel

    for adapter in (args.merge_adapter, args.adapter):
        if adapter is not None:
            model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for record in pending:
            annotation = record["annotation"]
            row = {"key": record["key"], "image_filename": annotation.get("image_filename"),
                   "image": str(record["image"]), "full_text": [],
                   "gold_medications": annotation.get("medications", []), "raw_response": "", "error": ""}
            with Image.open(record["image"]) as source:
                inputs = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": source.convert("RGB")},
                                                  {"type": "text", "text": FULLTEXT_PROMPT}]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                ).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0].strip()
            row["raw_response"] = raw
            try:
                row["full_text"] = [m["full_text"] for m in extract_fulltext_object(raw)["medicines"]]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
