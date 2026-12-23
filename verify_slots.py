#!/usr/bin/env python3
"""VLM verifier for slots (slot_vote.py): multiple choice over candidate drug names, read off the logits.

For each slot the model sees the prescription page, the slot's most frequent raw reading and up to
5 options (the top-4 pooled lexicon candidates plus the raw reading itself when it is not one of them,
shuffled with a fixed per-slot seed) and "None of these". One forward pass; the next-token
probabilities of the option letters are renormalised. `run` writes {key, slot, options, probs};
`merge` adds slot["verifier"] = {choice, p_choice, v_top, v_none, v_chosen, v_raw} to a slots JSONL.
"""

from __future__ import annotations

import argparse
import json
import random
import string
from collections import Counter
from pathlib import Path

PROMPT = ("This is a photo of a handwritten medical prescription from Egypt. A text-recognition system read one "
          "of its medicine lines as: \"{raw}\".\nLook at the prescription and decide which medicine name is "
          "actually written on that line.\n{options}\nAnswer with a single letter.")
NONE = "None of these (the name is different, or the line is not a medicine)"


def options_for(slot: dict, key: str, index: int) -> tuple[str, list[str]]:
    from evaluate_real_fields_from_fulltext import clean_pred_line, name_key
    raw = Counter(slot["raw_lines"]).most_common(1)[0][0]
    names = [c["entry"].upper() for c in slot["candidates"][:4]]
    raw_words = clean_pred_line(raw).split()
    raw_name = " ".join(w for w in raw_words[:3] if not any(ch.isdigit() for ch in w)) or (raw_words[0] if raw_words else "")
    if raw_name and all(name_key(raw_name) != name_key(n) for n in names):
        names.append(raw_name.upper())
    random.Random(f"{key}:{index}").shuffle(names)
    return raw, names + ["NONE"]


def build_options(slot: dict, key: str, index: int, max_candidates: int = 7) -> tuple[str, list[str]]:
    """Options v2 (trained verifier): up to max_candidates list entries plus the raw reading, de-duplicated by
    canonical name (so TAMSUL / TAMSUL CP collapse), shuffled with a fixed per-slot seed, then NONE."""
    from evaluate_real_fields_from_fulltext import NAME_NOISE, clean_pred_line, name_key
    raw = Counter(slot["raw_lines"]).most_common(1)[0][0]
    raw_words = clean_pred_line(raw).split()
    kept = [w for w in raw_words[:3] if not any(ch.isdigit() for ch in w) and not NAME_NOISE.fullmatch(w)]
    raw_name = " ".join(kept) or (raw_words[0] if raw_words else "")
    names, seen = [], set()
    for name in [c["entry"].upper() for c in slot["candidates"][:max_candidates]] + ([raw_name.upper()] if raw_name else []):
        k = name_key(name)
        if k and k not in seen:
            seen.add(k); names.append(name)
    random.Random(f"{key}:{index}").shuffle(names)
    return raw, names + ["NONE"]


def run(args) -> int:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pages = [json.loads(l) for l in args.slots.read_text().split("\n") if l.strip()]
    pages = [p for i, p in enumerate(pages) if i % args.num_shards == args.shard_index]
    done = set()
    if args.output.exists():
        done = {(r["key"], r["slot"]) for r in map(json.loads, filter(str.strip, args.output.read_text().split("\n")))}
    pixels = {"min_pixels": 256 * 28 * 28, "max_pixels": 2048 * 28 * 28} if args.adapter else {}
    processor = AutoProcessor.from_pretrained(args.model, **pixels)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto",
                                                        attn_implementation="sdpa")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    letters = string.ascii_uppercase
    letter_ids = [processor.tokenizer.convert_tokens_to_ids(c) for c in letters[:10]]
    images_dir = Path(args.images_dir)
    with args.output.open("a", encoding="utf-8") as out:
        for page in pages:
            todo = [i for i, s in enumerate(page["slots"]) if (page["key"], i) not in done]
            if not todo:
                continue
            with Image.open(page.get("image") or images_dir / page["image_filename"]) as source:
                image = source.convert("RGB")
            if args.image_mode == "blank":  # ablation J4: a white page of the same size
                image = Image.new("RGB", image.size, (255, 255, 255))
            pictures = [] if args.image_mode == "none" else [{"type": "image", "image": image}]
            for i in todo:
                raw, names = (build_options if args.adapter else options_for)(page["slots"][i], page["key"], i)
                text = PROMPT.format(raw=raw, options="\n".join(
                    f"{letters[j]}. {NONE if n == 'NONE' else n}" for j, n in enumerate(names)))
                inputs = processor.apply_chat_template(
                    [{"role": "user", "content": pictures + [{"type": "text", "text": text}]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    logits = model(**inputs).logits[0, -1].float()
                probs = torch.softmax(logits[letter_ids[:len(names)]], dim=0).tolist()
                out.write(json.dumps({"key": page["key"], "slot": i, "options": names, "builder": "v2" if args.adapter else "v1",
                                      "probs": [round(p, 5) for p in probs]}, ensure_ascii=False) + "\n")
                out.flush()
    return 0


def merge(args) -> int:
    from evaluate_real_fields_from_fulltext import clean_pred_line, name_key
    import evaluate_real_fields_from_fulltext as evaluator
    evaluator.NAME_MATCH = "canonical"
    answers = {}
    for path in args.verifier_outputs:
        for line in path.read_text().split("\n"):
            if line.strip():
                r = json.loads(line); answers[(r["key"], r["slot"])] = r
    missing = 0
    with args.output.open("w", encoding="utf-8") as out:
        for page in map(json.loads, filter(str.strip, args.slots.read_text().split("\n"))):
            for i, slot in enumerate(page["slots"]):
                r = answers.get((page["key"], i))
                if r is None:
                    missing += 1
                    slot["verifier"] = {"choice": None, "p_choice": 0.0, "v_top": 0.0, "v_none": 0.0, "v_chosen": 0.0, "v_raw": 0.0}
                    continue
                p = dict(zip(r["options"], r["probs"]))
                top = slot["candidates"][0]["entry"].upper() if slot["candidates"] else None
                raw, _ = options_for(slot, page["key"], i)
                k = 7 if r.get("builder") == "v2" else 4
                listed = {c["entry"].upper() for c in slot["candidates"][:k]}
                raw_opts = [o for o in r["options"] if o not in listed and o != "NONE"]
                chosen = [o for o in r["options"] if o != "NONE" and name_key(o) == name_key(slot["name"])]
                choice = max(p, key=p.get)
                slot["verifier"] = {"choice": choice, "p_choice": p[choice], "v_top": p.get(top, 0.0),
                                    "v_none": p.get("NONE", 0.0), "v_chosen": p[chosen[0]] if chosen else 0.0,
                                    "v_raw": p[raw_opts[0]] if raw_opts else 0.0}
            out.write(json.dumps(page, ensure_ascii=False) + "\n")
    print(f"merged; {missing} slots without verifier output -> {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--slots", type=Path, required=True); r.add_argument("--output", type=Path, required=True)
    r.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct"); r.add_argument("--images-dir", default="images")
    r.add_argument("--adapter", help="Trained verifier LoRA (train_verifier.py); switches to build_options (v2 options)")
    r.add_argument("--image-mode", choices=("page", "blank", "none"), default="page", help="ablation J4")
    r.add_argument("--num-shards", type=int, default=1); r.add_argument("--shard-index", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("--slots", type=Path, required=True); m.add_argument("--verifier-outputs", type=Path, nargs="+", required=True)
    m.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return run(args) if args.cmd == "run" else merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
