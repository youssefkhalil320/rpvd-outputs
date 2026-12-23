#!/usr/bin/env python3
"""Training / evaluation data for the trained slot verifier (train_verifier.py).

Train: slots built from the cross-fit answers on train pages (outputs/crossfit/fold{f}_heldout_n8_s*.jsonl;
fold f's model never trained on those pages). The search frequency prior of fold f is counted on fold f's
training half only, so a page never sees its own labels through the prior.
Dev: slots from the best system's own dev answers (outputs/slot_vote/8b_rl_lexv3/dev_slots.jsonl) - the
distribution the verifier will face.

Each slot becomes one multiple-choice item (verify_slots.build_options: up to 7 list candidates + the raw
reading, de-duplicated, shuffled, then NONE). The slot is aligned to a gold drug of its page (the
evaluator's exact + fuzzy alignment of the page's slot lines); the target is the option whose canonical name
equals that gold drug, else NONE. For train only, when the aligned gold name is in the list but not among
the options, it replaces a random wrong option with probability --inject (extra positives for drugs the
search missed). Writes JSONL {key, image, slot, raw, options, target, support_n, aligned_gold}.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import name_key
from rl_reward import _golds, _match
from search_v2 import Searcher
from slot_vote import SlotVoter, load_pages, slot_label
from verify_slots import build_options

PARAMS = (0.1, 0.2, 0.5, 0.0)  # dev-chosen search settings; exact-name clustering, majority naming
LEXICON = Path("data/drug_lexicon_v3_train.txt")


def items_for_page(key, image, slots, golds, lex_keys, rng, inject: float) -> list[dict]:
    texts = [s["text"] for s in slots]
    pairs, _, _ = _match(golds, texts)
    aligned = {p.index: g for g, p, _ in pairs}
    out = []
    for i, s in enumerate(slots):
        raw, options = build_options(s, key, i)
        gold = aligned.get(i)
        target = len(options) - 1  # NONE
        if gold is not None:
            gk = name_key(gold.medication_name)
            hits = [j for j, o in enumerate(options[:-1]) if name_key(o) == gk]
            if hits:
                target = hits[0]
            elif inject and gk in lex_keys and len(options) > 1 and rng.random() < inject:
                j = rng.randrange(len(options) - 1)
                entry = next((e for e in lex_keys[gk]), gold.medication_name.upper())
                options[j] = entry
                target = j
        out.append({"key": key, "image": image, "slot": i, "raw": raw, "options": options, "target": target,
                    "support_n": s["features"]["support_n"], "aligned_gold": gold.medication_name if gold else None,
                    "slot_label": s.get("label"),
                    # every distinct raw reading of the slot with its count (used by train_verifier --show-spellings)
                    "raw_spellings": Counter(s.get("raw_lines") or [raw]).most_common()})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=Path("outputs/verifier_data"))
    parser.add_argument("--inject", type=float, default=0.5)
    parser.add_argument("--keep-low-support-none", type=float, default=0.3,
                        help="Train only: fraction of NONE items from slots with support < 4 that is kept")
    parser.add_argument("--dev-slots", type=Path, default=Path("outputs/slot_vote/8b_rl_lexv3c10/dev_slots.jsonl"))
    parser.add_argument("--answers-glob", default="outputs/crossfit/fold{fold}_heldout_n8_s*.jsonl",
                        help="cross-fit readings of each fold's held-out half; {fold} is replaced")
    parser.add_argument("--annotations", type=Path, default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(args.annotations.read_text())}
    lexicon = [l.strip() for l in LEXICON.read_text().splitlines() if l.strip()]
    lex_keys: dict[str, list[str]] = {}
    for e in lexicon:
        lex_keys.setdefault(name_key(e), []).append(e)
    rng = random.Random(0)
    train, stats = [], {"pages": 0, "slots": 0}
    for fold in (0, 1):
        searcher = Searcher(LEXICON, Path("data/external/eg-drugs/eg_drugs.csv"),
                            args.annotations, Path(f"normalized_gold_v1/crossfit_v1_fold{fold}.json"))
        voter = SlotVoter(searcher, pool=False)
        samples = Path(args.outdir / f"fold{fold}_answers.jsonl")
        samples.write_text("".join(open(f).read() for f in sorted(glob.glob(args.answers_glob.format(fold=fold)))))
        for row, answers, golds in load_pages(samples, annotations):
            built = voter.build(answers, PARAMS, 0.0)
            slots = [{"text": s.text, "name": s.name, "features": s.features, "candidates": s.candidates,
                      "raw_lines": [l.text for l in s.lines], "label": slot_label(s, golds)} for s in built]
            train += items_for_page(row["key"], f"images/{row['image_filename']}", slots, golds, lex_keys, rng, args.inject)
            stats["pages"] += 1; stats["slots"] += len(slots)
    before = len(train)
    train = [x for x in train if x["support_n"] >= 4 or x["target"] != len(x["options"]) - 1
             or rng.random() < args.keep_low_support_none]
    print(f"train: kept {len(train)} of {before} items after down-sampling low-support NONE")
    dev = []
    for line in args.dev_slots.read_text().splitlines():
        page = json.loads(line)
        golds = _golds(annotations[page["key"]].get("medications") or [])
        dev += items_for_page(page["key"], f"images/{page['image_filename']}", page["slots"], golds, lex_keys, rng, 0.0)
    for name, items in (("train", train), ("dev", dev)):
        (args.outdir / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        none = sum(x["target"] == len(x["options"]) - 1 for x in items)
        print(f"{name}: {len(items)} items, NONE target {none} ({100 * none / len(items):.0f}%), "
              f"mean options {sum(len(x['options']) for x in items) / len(items):.1f}")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
