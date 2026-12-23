#!/usr/bin/env python3
"""Reader-likelihood scoring of each slot's list candidates (idea: let the image, not string distance, pick the entry).

For every slot of a page, the trained reader scores, given the page image, how likely it is to write each of the
slot's top-k list candidates (with the slot's trailing strength/form words) at the position where one of its own
readings wrote that line, and also its own most common raw reading of the line ("outside the list" option).
Score = sum of the token log-probabilities of the line, in the reader's own JSON answer format.

    run    score one shard of a slots file -> JSONL of per-slot log-likelihoods (GPU)
    merge  add features to a slots file: lik_name_gap (name's score minus the best candidate's, floored at -20),
           lik_margin (best minus second-best candidate), lik_raw_gap (raw reading minus best candidate),
           lik_name_best (1 when the slot's current name is the reader's top candidate)
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

FLOOR = 20.0


def raw_rep(slot: dict) -> str:
    return Counter(slot["raw_lines"]).most_common(1)[0][0] if slot.get("raw_lines") else slot["text"]


def prefix_for(page: dict, slot: dict) -> str:
    """The reader's answer up to the slot's line, from the first reading that wrote one of the slot's lines."""
    from postprocess_predictions import strip_leading_markers

    targets = set(slot.get("raw_lines") or [])
    for answer in page["raw_answers"]:
        if not answer:
            continue
        for pos, line in enumerate(answer):
            if isinstance(line, str) and strip_leading_markers(line) in targets:
                done = [json.dumps(l, ensure_ascii=False) for l in answer[:pos]]
                return '{"full_text":[' + "".join(d + "," for d in done) + '"'
    return '{"full_text":["'


def cmd_run(args) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from train_qwen3vl_2b_fulltext import load_real_split
    from train_qwen3vl_2b_grpo import completion_logprobs, prompt_inputs

    pages = [json.loads(l) for l in args.slots.read_text().split("\n") if l.strip()]
    pages = [p for i, p in enumerate(pages) if i % args.num_shards == args.shard_index]
    images = {r["key"]: r["image"] for r in load_real_split(args.annotations, args.split_file, args.split)}
    done = set()
    if args.output.exists():
        done = {json.loads(l)["key"] for l in args.output.open() if l.strip()}
    processor = AutoProcessor.from_pretrained(str(args.processor or args.model))
    model = AutoModelForImageTextToText.from_pretrained(str(args.model), dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model.eval()
    tok = processor.tokenizer
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(pages)} pages, {len(done)} done", flush=True)
    with args.output.open("a", encoding="utf-8") as out, torch.inference_mode():
        for page in pages:
            if page["key"] in done:
                continue
            inputs = prompt_inputs(processor, Path(images[page["key"]]), model.device)
            rows = []
            for i, slot in enumerate(page["slots"]):
                name, text = slot["name"], slot["text"]
                rest = text[len(name):] if name and text.startswith(name) else ""
                entries = [c["entry"] for c in slot.get("candidates", [])[:args.k]]
                if slot["features"].get("snapped") and name and name not in entries:
                    entries.append(name)
                options = [(e, e + rest) for e in entries] + [("__RAW__", raw_rep(slot))]
                prefix = prefix_for(page, slot)
                scores = []
                for _, line in options:
                    full = prefix + json.dumps(line, ensure_ascii=False)[1:-1] + '"'
                    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
                    ids = torch.tensor(enc["input_ids"], device=model.device)
                    logp = completion_logprobs(model, inputs, ids)
                    keep = [j for j, (_, end) in enumerate(enc["offset_mapping"]) if end > len(prefix)]
                    scores.append(float(logp[keep].sum()) if keep else 0.0)
                rows.append({"slot": i, "entries": entries, "ll": scores[:-1], "raw_ll": scores[-1]})
            out.write(json.dumps({"key": page["key"], "slots": rows}, ensure_ascii=False) + "\n")
            out.flush()
    return 0


def cmd_merge(args) -> int:
    scored = {}
    for f in sorted(glob.glob(args.scores)):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                scored[r["key"]] = {s["slot"]: s for s in r["slots"]}
    pages = [json.loads(l) for l in args.slots.read_text().split("\n") if l.strip()]
    missing = [p["key"] for p in pages if p["key"] not in scored]
    if missing:
        raise SystemExit(f"{len(missing)} pages have no scores, e.g. {missing[:3]}")
    with args.output.open("w", encoding="utf-8") as h:
        for p in pages:
            for i, slot in enumerate(p["slots"]):
                s = scored[p["key"]][i]
                ll = dict(zip(s["entries"], s["ll"]))
                ranked = sorted(ll.values(), reverse=True)
                best = ranked[0] if ranked else s["raw_ll"]
                second = ranked[1] if len(ranked) > 1 else best - FLOOR
                name_ll = ll.get(slot["name"])
                f = slot["features"]
                f["lik_name_gap"] = max(-FLOOR, (name_ll - best) if name_ll is not None else -FLOOR)
                f["lik_margin"] = min(FLOOR, best - second)
                f["lik_raw_gap"] = max(-FLOOR, min(FLOOR, s["raw_ll"] - best))
                f["lik_name_best"] = float(name_ll is not None and name_ll >= best)
            h.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(pages)} pages to {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--slots", type=Path, required=True)
    run.add_argument("--split", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--adapter")
    run.add_argument("--processor")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--k", type=int, default=5)
    run.add_argument("--num-shards", type=int, default=1)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--annotations", type=Path, default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    run.add_argument("--split-file", type=Path, default=Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    merge = sub.add_parser("merge")
    merge.add_argument("--slots", type=Path, required=True)
    merge.add_argument("--scores", required=True, help="glob of run outputs")
    merge.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
