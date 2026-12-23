#!/usr/bin/env python3
"""Multi-view reading, step 3: fuse page readings (33 per page) with zoomed line-crop readings (9 per detected box).

Modes (ablation):
  text     crop readings are extra one-line answers clustered with the page readings by text (as page readings are)
  box      a box's crop readings stay ONE group (position anchored: variant spellings of the same line cannot split)
           and are linked as a whole to the page slot that most of them match (same lexicon entry, or lead CER<=0.3);
           unlinked boxes are dropped
  box_new  as box, and unlinked boxes become new slots (lines the page readings missed)
A linked slot keeps its page-based name and features (support etc. from the page readings only); its candidate
pool also includes the crop readings' candidates, and the crop readings' majority entry is always among the first
options shown to the verifier. New features: crop_n, crop_support (share of the box's readings naming the slot's
entry), has_box, crop_only. Crop-only slots get page support 0. Writes slots JSONL like slot_vote.write_slots.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_real_fields_from_fulltext import safe_cer
from search_vote import parse
from slot_vote import Slot, load_pages, setup, slot_label

PARAMS = (0.1, 0.2, 0.5, 0.0)
CROP_BASE = 1000  # answer indices of crop readings start here


def crop_answers(path_glob: str) -> dict[str, list[tuple[int, list[str]]]]:
    """page key -> [(box index, [9 readings as one-line answers])]."""
    import glob
    out = defaultdict(list)
    for f in sorted(glob.glob(path_glob)):
        for r in map(json.loads, open(f)):
            page, box = r["key"].rsplit("__box", 1)
            readings = [parse(t) for t in [r["greedy"]] + r["samples"]]
            out[page].append((int(box), [x for x in readings if x]))
    return out


def fuse_page(voter, answers, boxes, mode: str) -> list[Slot]:
    n_page = sum(a is not None for a in answers)
    if mode == "text":
        extra = [lines[:1] for _, readings in boxes for lines in readings if lines]
        return voter.build(list(answers) + extra, PARAMS, 0.0)
    slots = voter.build(answers, PARAMS, 0.0)
    for s in slots:
        s.features.update(crop_n=0, crop_support=0.0, has_box=0.0, crop_only=0.0)
    used = set()
    for b, (box, readings) in enumerate(boxes):
        lines = []
        for i, reading in enumerate(readings):
            lines += voter.lines(reading[:1], CROP_BASE + 100 * b + i, PARAMS)
        if not lines:
            continue
        entries = Counter(l.entry for l in lines if l.entry)
        crop_entry = entries.most_common(1)[0][0] if entries else None

        def match(slot):
            ents = {l.entry for l in slot.lines if l.entry}
            leads = [l.lead for l in slot.lines if l.lead]
            return sum(1 for l in lines if (l.entry and l.entry in ents) or
                       (l.lead and leads and min(safe_cer(x, l.lead) for x in leads) <= 0.3))

        scored = sorted(((match(s), i) for i, s in enumerate(slots) if i not in used and s.features.get("crop_only", 0) == 0),
                        reverse=True)
        if scored and scored[0][0] >= max(2, len(lines) // 3):
            i = scored[0][1]
            used.add(i)
            slot = slots[i]
            page_lines = [l for l in slot.lines if l.answer < CROP_BASE]
            slot.lines = page_lines + lines
            voter.finish(slot, PARAMS, n_page, feature_lines=page_lines)
            slot.features["page_slots"] = len(slots)
        elif mode == "box_new":
            slot = Slot(lines=lines)
            voter.finish(slot, PARAMS, len(readings), feature_lines=lines)
            slot.features.update(support=0.0, support_n=0, in_greedy=0.0, mean_position=99.0, page_slots=len(slots))
            slots.append(slot)
        else:
            continue
        slot.features.update(crop_n=len(lines), has_box=1.0, crop_only=float(mode == "box_new" and slot.lines[0].answer >= CROP_BASE),
                             crop_support=(sum(l.entry == slot.name for l in lines) / len(lines)) if lines else 0.0)
        if crop_entry and crop_entry not in [c["entry"] for c in slot.candidates[:7]]:
            slot.candidates.insert(1, {"entry": crop_entry, "score": None, "dist": None})
            slot.candidates = slot.candidates[:10]
    for s in slots:
        s.features["page_slots"] = len(slots)
        s.features.setdefault("crop_n", 0); s.features.setdefault("crop_support", 0.0)
        s.features.setdefault("has_box", 0.0); s.features.setdefault("crop_only", 0.0)
    return slots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True, help="page answers (c3 style) for one split")
    parser.add_argument("--crop-readings", required=True, help="glob of crop reading files for the same split")
    parser.add_argument("--mode", choices=("text", "box", "box_new"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    voter, annotations = setup(Path("data/drug_lexicon_v3_train.txt"))
    voter.pool = False
    crops = crop_answers(args.crop_readings)
    stats = Counter()
    with args.output.open("w", encoding="utf-8") as handle:
        for row, answers, golds in load_pages(args.answers, annotations):
            slots = fuse_page(voter, answers, crops.get(row["key"], []), args.mode)
            stats["slots"] += len(slots)
            stats["linked"] += sum(1 for s in slots if s.features.get("has_box") and not s.features.get("crop_only"))
            stats["crop_only"] += sum(1 for s in slots if s.features.get("crop_only"))
            handle.write(json.dumps({
                "key": row["key"], "image_filename": row["image_filename"], "gold_medications": row["gold_medications"],
                "slots": [{"text": s.text, "name": s.name, "features": s.features, "candidates": s.candidates,
                           "raw_lines": [l.text for l in s.lines if l.answer < CROP_BASE] or [l.text for l in s.lines],
                           "label": slot_label(s, golds)} for s in slots]}, ensure_ascii=False) + "\n")
    print(args.mode, dict(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
