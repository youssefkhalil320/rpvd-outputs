#!/usr/bin/env python3
"""Merge LoRA adapters into a Qwen3-VL model and save it (plus processor) as a standalone model directory.

Adapters are merged in order. `--best-of RUN_DIR` appends the run's checkpoint with the highest dev
post-search F1 (RUN_DIR/dev_eval/summary.json) and records the choice in the output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration


def best_checkpoint(run_dir: Path) -> tuple[Path, dict]:
    rows = json.loads((run_dir / "dev_eval" / "summary.json").read_text())
    best = max(rows, key=lambda r: r["dev_pp/name_f1"])
    tag = f"epoch_{best['epoch']}" if "epoch" in best else f"seen_{best['images_seen']}"
    return run_dir / "dev_eval" / f"{tag}_adapter", best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", type=Path, action="append", default=[])
    parser.add_argument("--best-of", type=Path, help="Training run whose best dev checkpoint is merged last")
    parser.add_argument("--processor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "config.json").exists():
        print(f"{args.output} already exists; nothing to do")
        return 0
    adapters = list(args.adapter)
    note = {"base_model": args.base_model, "adapters": [str(a) for a in adapters]}
    if args.best_of:
        path, row = best_checkpoint(args.best_of)
        adapters.append(path)
        note.update(best_of=str(args.best_of), selected=str(path), dev_post_search_f1=row["dev_pp/name_f1"])
    model_class = Qwen3VLForConditionalGeneration if "qwen" in args.base_model.lower() else AutoModelForImageTextToText
    model = model_class.from_pretrained(args.base_model, dtype=torch.bfloat16)
    for adapter in adapters:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload(safe_merge=True)
        print(f"merged {adapter}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output))
    AutoProcessor.from_pretrained(args.processor).save_pretrained(str(args.output))
    (args.output / "merge_provenance.json").write_text(json.dumps(note, indent=1) + "\n")
    print(json.dumps(note, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
