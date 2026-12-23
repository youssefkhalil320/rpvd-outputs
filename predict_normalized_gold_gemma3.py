#!/usr/bin/env python3
"""Predict medication full-text for normalized-gold images with Gemma or Qwen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tqdm.auto import tqdm

import gemma3_extract_synthpres as gemma
from qwen3vl_extract_synthpres import completed_keys
from train_qwen3vl_2b_fulltext import load_dotenv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", type=Path,
        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
    )
    parser.add_argument("--model", default="google/gemma-3-4b-it")
    parser.add_argument(
        "--model-family", choices=("gemma3", "qwen3vl"), default="gemma3",
    )
    parser.add_argument(
        "--adapter", type=Path,
        default=Path("outputs/gemma3_4b_fulltext_lora/final_adapter"),
    )
    parser.add_argument(
        "--base-only", action="store_true",
        help="Run the original base model without the trained adapter.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/gemma3_4b_normalized_gold_predictions.jsonl"),
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--attn-implementation", choices=("eager", "sdpa"), default="sdpa")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    records = []
    seen: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Annotation {index} is not an object")
        image_value = item.get("image_path")
        if not isinstance(image_value, str) or not image_value.strip():
            raise ValueError(f"Annotation {index} has no image_path")
        image_path = Path(image_value)
        if not image_path.is_absolute():
            image_path = path.parent.parent / image_path
        image_path = image_path.resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Annotation {index} image not found: {image_path}")
        key = image_path.stem
        if key in seen:
            raise ValueError(f"Duplicate image key: {key}")
        seen.add(key)
        records.append({"key": key, "image": image_path, "annotation": item})
    return records


def main() -> int:
    args = parse_args()
    load_dotenv(args.env_file)
    records = load_records(args.annotations.resolve())
    if args.limit > 0:
        records = records[:args.limit]
    done = set() if args.no_resume else completed_keys(args.output)
    pending = [record for record in records if record["key"] not in done]
    print(
        f"Images: {len(records)} | completed: {len(done)} | pending: {len(pending)}",
        flush=True,
    )
    if not pending:
        return 0

    model_args = SimpleNamespace(
        model=args.model,
        adapter=None if args.base_only else args.adapter,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=False,
        quantization="none",
    )
    if args.model_family == "gemma3":
        load_model = gemma.load_model
        infer = gemma.infer
    else:
        import qwen3vl_extract_synthpres as qwen

        load_model = qwen.load_model
        infer = qwen.infer
    model, processor = load_model(model_args)
    # Merging removes per-token PEFT dispatch overhead during this 2,000-image run.
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload(safe_merge=True)
        model.eval()
        print("Merged LoRA adapter into the in-memory base model", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.no_resume else "a"
    with args.output.open(mode, encoding="utf-8") as output:
        for record in tqdm(pending, desc="Predicting full text", unit="image"):
            annotation = record["annotation"]
            row: dict[str, Any] = {
                "key": record["key"],
                "image_filename": annotation.get("image_filename"),
                "image": str(record["image"]),
                "full_text": [],
                "gold_medications": annotation.get("medications", []),
                "raw_response": "",
                "error": "",
            }
            try:
                medicines, row["raw_response"] = infer(
                    model, processor, record["image"], args.max_new_tokens, True
                )
                row["full_text"] = [item["full_text"] for item in medicines]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(f"\n{record['image'].name}: {row['error']}", file=sys.stderr)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
