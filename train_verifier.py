#!/usr/bin/env python3
"""Fine-tune Qwen3-VL as the slot verifier (multiple choice over candidate drug names, NONE last).

Items come from build_verifier_data.py. The prompt is verify_slots.PROMPT (page image + raw reading + lettered
options); the loss is cross-entropy over the option-letter logits at the answer position - exactly the
quantity verify_slots.py reads at inference. LoRA (r16) on the language model; vision frozen.
After each epoch the full dev set is scored and written in verify_slots `run` output format
(dev_eval/epoch_N_verifier.jsonl, merge-able with verify_slots.py merge), with the adapter and metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import string
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

from verify_slots import NONE, PROMPT

LETTERS = string.ascii_uppercase


CROP_NOTE = "\nThe second image is a zoomed view of that line."
NO_CROP_NOTE = "\n(That line could not be located on the page.)"
USE_CROPS = False
SHOW_SPELLINGS = False  # --show-spellings: list every distinct raw reading of the slot with its count
BD_PROMPT = ("This image is a single handwritten word cropped from a doctor's prescription in Bangladesh. A "
             "text-recognition system read it as: \"{raw}\".\nLook at the image and decide which medicine name is "
             "actually written.\n{options}\nAnswer with a single letter.")
IEHHR_PROMPT = ("This image is one handwritten line from a 17th-century marriage record in old Catalan. A "
                "text-recognition system read one word on it as: \"{raw}).\nLook at the line and decide how that "
                "word is actually written.\n{options}\nAnswer with a single letter.")
ACTIVE_PROMPT = PROMPT
NO_IMAGE = False  # --no-image: ablation J4, options and raw reading only


def messages(item: dict, image) -> list[dict]:
    text = ACTIVE_PROMPT.format(raw=item["raw"], options="\n".join(
        f"{LETTERS[j]}. {NONE if o == 'NONE' else o}" for j, o in enumerate(item["options"])))
    content = [] if NO_IMAGE else [{"type": "image", "image": image}]
    if SHOW_SPELLINGS and item.get("raw_spellings"):
        seen = "; ".join(f"{t} ({n}x)" for t, n in item["raw_spellings"])
        text = text.replace("\nAnswer with a single letter.", f"\nAll readings of this line: {seen}.\nAnswer with a single letter.")
    if USE_CROPS:
        if item.get("crop"):
            content.append({"type": "image", "image": load_image(item["crop"])})
            text = text.replace("\nAnswer with a single letter.", CROP_NOTE + "\nAnswer with a single letter.")
        else:
            text = text.replace("\nAnswer with a single letter.", NO_CROP_NOTE + "\nAnswer with a single letter.")
    return [{"role": "user", "content": content + [{"type": "text", "text": text}]}]


def load_image(path: str):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def option_logits(model, processor, item, letter_ids, device):
    inputs = processor.apply_chat_template(messages(item, load_image(item["image"])), tokenize=True,
                                           add_generation_prompt=True, return_dict=True, return_tensors="pt").to(device)
    logits = model(**inputs).logits[0, -1].float()
    return logits[letter_ids[:len(item["options"])]]


def evaluate(model, processor, items, letter_ids, device, out_path: Path) -> dict:
    model.eval()
    correct = pos = pos_correct = none_pred = none_true = none_both = 0
    hi = hi_correct = 0
    with out_path.open("w", encoding="utf-8") as out, torch.inference_mode():
        for item in items:
            probs = torch.softmax(option_logits(model, processor, item, letter_ids, device), dim=0).tolist()
            pred = max(range(len(probs)), key=probs.__getitem__)
            none = len(item["options"]) - 1
            correct += pred == item["target"]
            if item["target"] != none:
                pos += 1; pos_correct += pred == item["target"]
            none_pred += pred == none; none_true += item["target"] == none; none_both += pred == none == item["target"]
            if item["support_n"] >= 4:
                hi += 1; hi_correct += pred == item["target"]
            out.write(json.dumps({"key": item["key"], "slot": item["slot"], "options": item["options"], "builder": "v2",
                                  "probs": [round(p, 5) for p in probs]}, ensure_ascii=False) + "\n")
    model.train()
    return {"accuracy": correct / len(items), "positive_accuracy": pos_correct / max(pos, 1),
            "none_precision": none_both / max(none_pred, 1), "none_recall": none_both / max(none_true, 1),
            "support4_accuracy": hi_correct / max(hi, 1), "items": len(items)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/verifier_data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-dev", type=int, default=0)
    parser.add_argument("--train-file", type=Path, help="Default: <data-dir>/train.jsonl")
    parser.add_argument("--dev-file", type=Path, help="Default: <data-dir>/dev.jsonl")
    parser.add_argument("--crops", action="store_true", help="Show the item's line crop as a second image")
    parser.add_argument("--eval-only", type=Path, help="Items file to score with --adapter (no training); "
                                                         "writes <output-dir>/<stem>_verifier.jsonl")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompt", choices=("prescription", "bd", "iehhr"), default="prescription",
                        help="bd: word-crop prompt for the Doctor's Handwritten Prescription BD benchmark")
    parser.add_argument("--none-weight", type=float, default=1.0, help="loss weight of items whose target is NONE")
    parser.add_argument("--show-spellings", action="store_true", help="add all raw readings of the slot to the prompt")
    parser.add_argument("--no-image", action="store_true", help="leave the page image out of the prompt")
    parser.add_argument("--max-pixels", type=int, default=2048 * 28 * 28)
    parser.add_argument("--device-map", default="", help="'auto' splits the model over all visible GPUs (32B); default one GPU")
    parser.add_argument("--limit-train", type=int, default=0, help="smoke tests: first N training items only")
    args = parser.parse_args()
    global USE_CROPS, ACTIVE_PROMPT, SHOW_SPELLINGS, NO_IMAGE
    NO_IMAGE = args.no_image
    USE_CROPS = args.crops
    SHOW_SPELLINGS = args.show_spellings
    if args.prompt in ("bd", "iehhr"):
        ACTIVE_PROMPT = BD_PROMPT if args.prompt == "bd" else IEHHR_PROMPT
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    random.seed(args.seed); torch.manual_seed(args.seed)
    load = lambda p: [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    train = load(args.train_file or args.data_dir / "train.jsonl") if not args.eval_only else []
    dev = load(args.dev_file or args.data_dir / "dev.jsonl") if not args.eval_only else load(args.eval_only)
    if args.limit_dev:
        dev = dev[:args.limit_dev]
    if args.limit_train:
        train = train[:args.limit_train]
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 28 * 28, max_pixels=args.max_pixels)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            **({"device_map": args.device_map} if args.device_map else {}))
    model.config.use_cache = False
    model.model.visual.requires_grad_(False)
    if args.eval_only:
        if args.adapter:  # no adapter = the untrained base model as a zero-shot multiple-choice judge
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
        if not args.device_map:
            model = model.to("cuda")
        letter_ids = [processor.tokenizer.convert_tokens_to_ids(c) for c in LETTERS[:10]]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        metrics = evaluate(model, processor, dev, letter_ids, "cuda", args.output_dir / f"{args.eval_only.stem}_verifier.jsonl")
        print("eval-only", json.dumps(metrics), flush=True)
        return 0
    targets = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
               r"mlp\.(gate_proj|up_proj|down_proj))")
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                             bias="none", target_modules=targets, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    device = "cuda"
    (model if args.device_map else model.to(device)).train()
    letter_ids = [processor.tokenizer.convert_tokens_to_ids(c) for c in LETTERS[:10]]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.0)
    total = args.epochs * math.ceil(len(train) / args.grad_accum)
    warmup = max(1, int(0.05 * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (total - s) / max(1, total - warmup)) if s >= warmup else (s + 1) / warmup)
    out = args.output_dir; (out / "dev_eval").mkdir(parents=True, exist_ok=True)
    summary = []
    step, running, t0 = 0, 0.0, time.time()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train)
        for i, item in enumerate(train, 1):
            logits = option_logits(model, processor, item, letter_ids, device)
            loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([item["target"]], device=logits.device)) / args.grad_accum
            if item["target"] == len(item["options"]) - 1:
                loss = loss * args.none_weight
            loss.backward()
            running += loss.item()
            if i % args.grad_accum == 0 or i == len(train):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    print(f"epoch {epoch} step {step}/{total} loss {running / 25:.4f} lr {scheduler.get_last_lr()[0]:.2e} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
                    running = 0.0
        metrics = evaluate(model, processor, dev, letter_ids, device, out / "dev_eval" / f"epoch_{epoch}_verifier.jsonl")
        model.save_pretrained(out / "dev_eval" / f"epoch_{epoch}_adapter")
        summary.append({"epoch": epoch, **metrics})
        (out / "dev_eval" / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"epoch {epoch} dev {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
