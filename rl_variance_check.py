#!/usr/bin/env python3
"""Pre-RL check: does sampling give within-image reward variance (GRPO's learning signal)?

Samples --group answers per image for --images real train images at each --temperature,
scores them with rl_reward.image_reward, and reports per-temperature:
  * share of groups whose rewards are not all equal (groups with zero spread give GRPO no signal);
  * mean within-group reward std and mean number of distinct answers;
  * mean reward of samples vs the greedy answer, and generation seconds per group.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from postprocess_predictions import load_lexicon
from qwen3vl_extract_synthpres import load_model
from rl_reward import image_reward
from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT, load_real_split


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--split-file", type=Path,
                        default=Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    parser.add_argument("--annotations", type=Path,
                        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--images", type=int, default=50)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--temperature", type=float, action="append")
    parser.add_argument("--snap-threshold", type=float, default=0.4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    temperatures = args.temperature or [0.7, 1.0]

    records = load_real_split(args.annotations, args.split_file, "train")
    random.Random(args.seed).shuffle(records)
    records = records[:args.images]
    lexicon = load_lexicon(Path("egy_drugs_db.txt"))
    model, processor = load_model(SimpleNamespace(
        model="Qwen/Qwen3-VL-2B-Instruct", adapter=args.adapter, dtype="bf16",
        attn_implementation="sdpa", trust_remote_code=False, quantization="none"))
    model = model.merge_and_unload(safe_merge=True).eval()
    torch.manual_seed(args.seed)

    rows = []
    for record in records:
        with Image.open(record["image"]) as source:
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": source.convert("RGB")},
                                              {"type": "text", "text": FULLTEXT_PROMPT}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            ).to(model.device)
        prompt_length = inputs["input_ids"].shape[1]

        def decode(generated):
            return [text.strip() for text in processor.batch_decode(
                generated[:, prompt_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]

        with torch.inference_mode():
            greedy = decode(model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False))[0]
        row = {"key": record["key"], "greedy_reward":
               image_reward(greedy, record["gold_medications"], lexicon, args.snap_threshold).total}
        for temperature in temperatures:
            start = time.time()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                                           temperature=temperature, top_p=1.0, top_k=0,
                                           num_return_sequences=args.group)
            seconds = time.time() - start
            texts = decode(generated)
            rewards = [image_reward(t, record["gold_medications"], lexicon, args.snap_threshold).total
                       for t in texts]
            row[f"t{temperature}"] = {"rewards": rewards, "distinct": len(set(texts)), "seconds": seconds,
                                      "new_tokens": int((generated[:, prompt_length:] != processor.tokenizer.pad_token_id).sum())}
        rows.append(row)
        print(json.dumps({"key": row["key"], **{k: v["rewards"] for k, v in row.items() if k.startswith("t")}}),
              flush=True)

    summary = {"images": len(rows), "group": args.group,
               "greedy_mean_reward": statistics.mean(r["greedy_reward"] for r in rows)}
    for temperature in temperatures:
        groups = [r[f"t{temperature}"] for r in rows]
        summary[f"t{temperature}"] = {
            "groups_with_spread": sum(max(g["rewards"]) > min(g["rewards"]) for g in groups) / len(groups),
            "mean_within_group_std": statistics.mean(statistics.pstdev(g["rewards"]) for g in groups),
            "mean_distinct_answers": statistics.mean(g["distinct"] for g in groups),
            "mean_sample_reward": statistics.mean(x for g in groups for x in g["rewards"]),
            "mean_best_of_group_reward": statistics.mean(max(g["rewards"]) for g in groups),
            "seconds_per_group": statistics.mean(g["seconds"] for g in groups),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
