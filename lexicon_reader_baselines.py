#!/usr/bin/env python3
"""Baselines J4-noreader, J5-trie and J5-retrieval (outputs/final_gaps/PREREGISTRATION_J456.md).

trie       constrained decoding: every full_text line must begin with a list-v3 name.
retrieval  the greedy reading's lines and their 7 nearest list names go into the prompt; the model reads again.
noreader   the verifier is asked about chunks of 8 list names without any reading.
trie and retrieval write rows {key, image_filename, gold_medications, raw_response}; noreader {key, names: {name: prob}}.
All resume by key.
"""

from __future__ import annotations

import argparse
import json
import random
import string
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor

from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT, load_real_split

LEXICON = Path("data/drug_lexicon_v3_train.txt")
SPLIT = Path("normalized_gold_v1/real_train_dev_test_split_v2.json")
GOLD = Path("normalized_gold_v1/merged_normalized_gold_annotations.json")
END = "$"
CLOSERS = set('",]} \n')
NOREADER_PROMPT = ("This is a photo of a handwritten medical prescription from Egypt.\nLook at the prescription and decide "
                   "which of these medicine names is written on it.\n{options}\nAnswer with a single letter.")


def build_trie(words) -> dict:
    root: dict = {}
    for word, value in words:
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node.setdefault(END * 2, []).append(value)  # two-character key: never collides with a character
    return root


class NameTrie(LogitsProcessor):
    def __init__(self, tokenizer, entries: list[str], prompt_length: int):
        self.tokenizer, self.start = tokenizer, prompt_length
        self.entries = set(entries)
        self.names = build_trie((e, e) for e in entries)
        tokens = [(tokenizer.decode([i]), i) for i in range(len(tokenizer)) if i not in tokenizer.all_special_ids]
        self.vocab = build_trie((t.upper(), i) for t, i in tokens if t and "\ufffd" not in t)
        self.cache: dict[str, torch.Tensor] = {}

    def everything(self, node: dict, only=None) -> list[int]:
        out = list(node.get(END * 2, []))
        for ch, child in node.items():
            if ch != END * 2 and (only is None or ch in only):
                out += self.everything(child, only)
        return out

    def allowed(self, prefix: str) -> torch.Tensor:
        if prefix not in self.cache:
            node = self.names
            for ch in prefix:
                if ch not in node:  # beam search can keep a beam that already left the trie: it gets no tokens (dead beam)
                    self.cache[prefix] = torch.tensor([], dtype=torch.long)
                    return self.cache[prefix]
                node = node[ch]
            found: set[int] = set()
            stack = [(node, self.vocab)]
            while stack:
                name, tok = stack.pop()
                for ch, child in tok.items():
                    if ch == END * 2:
                        continue
                    if ch in name:
                        found.update(child.get(END * 2, []))
                        stack.append((name[ch], child))
                    if END * 2 in name and ch == " ":
                        found.update(self.everything(child))
                    if END * 2 in name and ch == '"':
                        found.update(self.everything(child, CLOSERS))
            self.cache[prefix] = torch.tensor(sorted(found), dtype=torch.long)
        return self.cache[prefix]

    def open_name(self, text: str) -> str | None:
        """The unfinished name at the end of the text, or None where decoding is free."""
        begin = text.find("[")
        if begin < 0:
            return None
        inside, current, escaped = False, "", False
        for ch in text[begin + 1:]:
            if not inside:
                if ch == "]":
                    return None
                if ch == '"':
                    inside, current = True, ""
            elif escaped:
                escaped = False; current += ch
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                inside = False
            else:
                current += ch
        if not inside:
            return None
        name = current.upper()
        if any(name[:i] in self.entries for i, ch in enumerate(name) if ch == " "):
            return None  # a complete list name followed by a space: the rest of the line is free
        return name

    def __call__(self, input_ids, scores):
        for row, text in enumerate(self.tokenizer.batch_decode(input_ids[:, self.start:], skip_special_tokens=False)):
            name = self.open_name(text)
            if name is None:
                continue
            ids = self.allowed(name).to(scores.device)
            if len(ids) == 0:
                scores[row] = -float("inf")
                continue
            kept = scores[row, ids].clone()
            scores[row] = -float("inf")
            scores[row, ids] = kept
        return scores


def load_model(args):
    processor = AutoProcessor.from_pretrained(args.processor or args.model, **args.pixels)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    return processor, model.eval()


def encode(processor, model, image, text):
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(model.device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    return inputs


def retrieval_prompt(searcher, lines: list[str], k: int = 7) -> str:
    from evaluate_real_fields_from_fulltext import clean_pred_line
    if not lines:
        return FULLTEXT_PROMPT
    shown = []
    for i, line in enumerate(lines, 1):
        words, best = clean_pred_line(line).split(), {}
        for entry, distance, _ in searcher.candidates(words) if words else []:
            best[entry] = min(distance, best.get(entry, 9.0))
        shown.append(f'{i}. "{line}" - similar names: {"; ".join(sorted(best, key=lambda e: (best[e], e))[:k])}')
    return (FULLTEXT_PROMPT + "\n\nA first automatic reading of this prescription gave the lines below. For each line, similar names from a "
            "list of medicines sold in Egypt are shown. The reading can be wrong, and the right name may not be among the similar "
            "names. Check each line against the image, then answer in the schema above.\n" + "\n".join(shown))


def train_names() -> list[str]:
    from search_v2 import Searcher
    s = Searcher(LEXICON, Path("data/external/eg-drugs/eg_drugs.csv"), GOLD, SPLIT)
    names = sorted(s.freq)
    random.Random(42).shuffle(names)
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("trie", "retrieval", "noreader"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--processor")
    parser.add_argument("--adapter")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--first-reading", type=Path, help="retrieval: rows with full_text lines (fair_compare <split>_raw.jsonl)")
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.pixels = {"min_pixels": 256 * 28 * 28, "max_pixels": 2048 * 28 * 28} if args.mode == "noreader" else {}
    records = load_real_split(GOLD, SPLIT, args.split)[args.shard_index::args.num_shards]
    records = records[:args.limit] if args.limit else records
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["key"] for l in args.output.open() if l.strip()} if args.output.exists() else set()
    processor, model = load_model(args)
    if args.mode == "trie":
        from postprocess_predictions import load_lexicon
        trie = NameTrie(processor.tokenizer, load_lexicon(LEXICON), 0)
    if args.mode == "retrieval":
        from search_v2 import Searcher
        searcher = Searcher(LEXICON, Path("data/external/eg-drugs/eg_drugs.csv"), GOLD, SPLIT)
        first = {r["key"]: r["full_text"] for r in map(json.loads, args.first_reading.open())}
    if args.mode == "noreader":
        names = train_names()
        letters = [processor.tokenizer.convert_tokens_to_ids(c) for c in string.ascii_uppercase[:9]]
    with args.output.open("a", encoding="utf-8") as out:
        for r in records:
            if r["key"] in done:
                continue
            with Image.open(r["image"]) as source:
                image = source.convert("RGB")
            row = {"key": r["key"], "image_filename": r["image_filename"], "gold_medications": r["gold_medications"]}
            with torch.inference_mode():
                if args.mode == "noreader":
                    row["names"] = {}
                    for c in range(0, len(names), 8):
                        chunk = names[c:c + 8]
                        options = "\n".join(f"{string.ascii_uppercase[j]}. {n}" for j, n in enumerate(chunk + ["None of these"]))
                        logits = model(**encode(processor, model, image, NOREADER_PROMPT.format(options=options)), logits_to_keep=1).logits[0, -1].float()
                        for n, p in zip(chunk, torch.softmax(logits[letters[:len(chunk) + 1]], 0).tolist()):
                            row["names"][n] = round(p, 5)
                else:
                    text = FULLTEXT_PROMPT if args.mode == "trie" else retrieval_prompt(searcher, first[r["key"]])
                    inputs = encode(processor, model, image, text)
                    length = inputs["input_ids"].shape[1]
                    extra = {}
                    if args.mode == "trie":
                        trie.start = length
                        extra = {"logits_processor": [trie]}
                    got = model.generate(**inputs, max_new_tokens=256 if args.mode == "trie" else 512, do_sample=False, num_beams=args.beams, **extra)
                    row["raw_response"] = processor.batch_decode(got[:, length:], skip_special_tokens=True,
                                                                 clean_up_tokenization_spaces=False)[0].strip()
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
