#!/usr/bin/env python3
"""Run Gemma 3 plus a trained PEFT adapter on the SynthPresV1 test split."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image

import qwen3vl_extract_synthpres as shared


def load_model(args):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    if args.adapter is not None and not args.adapter.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")
    dtype = {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]
    model_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": "auto",
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if args.quantization != "none":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=args.quantization == "4bit",
            load_in_8bit=args.quantization == "8bit",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    base_model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model, token=os.environ.get("HF_TOKEN"), **model_kwargs
    )
    model = (
        PeftModel.from_pretrained(base_model, str(args.adapter))
        if args.adapter is not None else base_model
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        str(args.adapter) if args.adapter is not None else args.model,
        token=os.environ.get("HF_TOKEN"),
        trust_remote_code=args.trust_remote_code,
    )
    return model, processor


def infer(
    model, processor, image_path: Path, max_new_tokens: int, full_text_only: bool
):
    import torch

    if not full_text_only:
        raise ValueError("The Gemma adapter was trained with --full-text-only")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": shared.FULLTEXT_PROMPT},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

    inputs = inputs.to(model.device)
    model_dtype = next(model.parameters()).dtype
    for key, value in inputs.items():
        if torch.is_floating_point(value):
            inputs[key] = value.to(dtype=model_dtype)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    prompt_length = inputs["input_ids"].shape[1]
    raw = processor.batch_decode(
        generated[:, prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    return shared.extract_fulltext_object(raw)["medicines"], raw


if __name__ == "__main__":
    from train_qwen3vl_2b_fulltext import load_dotenv

    load_dotenv(Path(".env"))
    shared.DEFAULT_MODEL = "google/gemma-3-4b-it"
    shared.load_model = load_model
    shared.infer = infer
    raise SystemExit(shared.main())
