#!/usr/bin/env python3
"""Extract structured medicine details from SynthPresV1 with Qwen3-VL."""

from __future__ import annotations

import argparse
import os
import json
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm.auto import tqdm


DEFAULT_DATASET = os.environ.get("SYNTHPRES_DATASET", "SynthPresV1")  # synthetic pages; not used by the final readers
DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
FULLTEXT_PROMPT = """Read the handwritten prescription and transcribe every medication line exactly as written.
Include the medicine or product name, strength or dose, quantity, and dosage form when present.
Do not include usage instructions, frequency, doctor details, or printed template text.
Preserve the top-to-bottom order and return valid JSON only in this exact schema:
{"full_text":["first medication line","second medication line"]}
If no medication line is readable, return {"full_text":[]}."""
PROMPT = """You are reading a synthetic handwritten medical prescription.
Extract every prescribed medicine/product line. Preserve the medicine text as
written, including the brand/product name, dose or strength, dosage form, and
quantity. Also separate those components into structured fields and determine
the administration route when it is written or unambiguously implied by the
dosage form (for example, CAPS/TABS/SUSP. = ORAL and SUPP. = RECTAL). Use an
empty string for a component or route that cannot be determined; do not guess.
Do not extract frequency, directions, doctor details, or printed template text.

Return valid JSON only, using exactly this schema:
{"medicines": [{"full_text": "HICILLIN 125MG/5ML SUSP. 80ML", "medicine_name": "HICILLIN", "dose": "125MG/5ML", "dosage_form": "SUSP.", "quantity": "80ML", "route": "ORAL"}]}

Preserve the top-to-bottom order and preserve spelling and capitalization from
the image in full_text. If no medicine is readable, return {"medicines": []}."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--adapter", type=Path,
        help="Optional PEFT/LoRA adapter directory to load on top of --model.",
    )
    parser.add_argument(
        "--full-text-only", action="store_true",
        help="Use the full_text-only prompt/schema used during LoRA training.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/SynthPresV1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/qwen3vl_32b_test_structured.jsonl"))
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N images (0 = all).")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--quantization", choices=("none", "4bit", "8bit"), default="none")
    parser.add_argument("--attn-implementation", choices=("eager", "sdpa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite output instead of skipping completed keys.")
    parser.add_argument("--skip-download", action="store_true",
                        help="Use the local <data-dir>/samples/test without touching the Hub.")
    return parser.parse_args()


def download_test_set(repo_id: str, data_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=data_dir,
        allow_patterns=["samples/test/*.jpg", "samples/test/*.json"],
    )
    test_dir = data_dir / "samples" / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Downloaded dataset has no test directory: {test_dir}")
    return test_dir


MEDICINE_FIELDS = (
    "full_text",
    "medicine_name",
    "dose",
    "dosage_form",
    "quantity",
    "route",
)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse the model response, tolerating Markdown fences or leading prose."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("response contains no JSON object")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict) or not isinstance(value.get("medicines"), list):
        raise ValueError("response does not match the medicines schema")
    medicines = []
    for index, medicine in enumerate(value["medicines"]):
        if not isinstance(medicine, dict):
            raise ValueError(f"medicines[{index}] must be an object")
        if any(not isinstance(medicine.get(field, ""), str) for field in MEDICINE_FIELDS):
            raise ValueError(f"medicines[{index}] fields must be strings")
        normalized = {field: medicine.get(field, "").strip() for field in MEDICINE_FIELDS}
        if normalized["full_text"] or normalized["medicine_name"]:
            medicines.append(normalized)
    return {"medicines": medicines}


def extract_fulltext_object(text: str) -> dict[str, Any]:
    """Parse the full-text-only schema and adapt it to the output JSONL format."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("response contains no JSON object")
        value = json.loads(cleaned[start : end + 1])
    lines = value.get("full_text") if isinstance(value, dict) else None
    if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
        raise ValueError("response does not match the full_text schema")
    medicines = []
    for line in lines:
        line = line.strip()
        if line:
            medicines.append({
                "full_text": line,
                "medicine_name": "",
                "dose": "",
                "dosage_form": "",
                "quantity": "",
                "route": "",
            })
    return {"medicines": medicines}


def completed_keys(output: Path) -> set[str]:
    done: set[str] = set()
    if not output.exists():
        return done
    with output.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {output}:{line_number}: {exc}") from exc
            if row.get("key") and not row.get("error"):
                done.add(row["key"])
    return done


def load_model(args: argparse.Namespace):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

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
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=args.quantization == "4bit",
            load_in_8bit=args.quantization == "8bit",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, **model_kwargs)
    if args.adapter is not None:
        from peft import PeftModel

        if not args.adapter.is_dir():
            raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    processor = AutoProcessor.from_pretrained(
        str(args.adapter) if args.adapter is not None else args.model,
        trust_remote_code=args.trust_remote_code,
    )
    return model, processor


def infer(
    model, processor, image_path: Path, max_new_tokens: int, full_text_only: bool
) -> tuple[list[dict[str, str]], str]:
    import torch

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": FULLTEXT_PROMPT if full_text_only else PROMPT},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

    # With device_map="auto", inputs enter through the embedding device.
    inputs = inputs.to(model.device)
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
    parser = extract_fulltext_object if full_text_only else extract_json_object
    return parser(raw)["medicines"], raw


def main() -> int:
    args = parse_args()
    test_dir = (args.data_dir / "samples" / "test" if args.skip_download
                else download_test_set(args.dataset, args.data_dir))
    images = sorted(test_dir.glob("*.jpg"))
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No JPG test images found in {test_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.no_resume else completed_keys(args.output)
    pending = [path for path in images if path.stem not in done]
    print(f"Test images: {len(images)} | completed: {len(done)} | pending: {len(pending)}")
    if not pending:
        return 0

    model, processor = load_model(args)
    mode = "w" if args.no_resume else "a"
    with args.output.open(mode, encoding="utf-8") as output:
        for image_path in tqdm(pending, desc="Extracting medicines", unit="image"):
            annotation_path = image_path.with_suffix(".json")
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            row: dict[str, Any] = {
                "key": image_path.stem,
                "image": str(image_path),
                "medicines": [],
                # Kept for later evaluation; these labels are never sent to the model.
                "ground_truth": annotation.get("medicines", []),
                "raw_response": "",
                "error": "",
            }
            try:
                row["medicines"], row["raw_response"] = infer(
                    model, processor, image_path, args.max_new_tokens,
                    args.full_text_only,
                )
            except Exception as exc:  # Save the failure so a long job keeps progressing.
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(f"\n{image_path.name}: {row['error']}", file=sys.stderr)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
