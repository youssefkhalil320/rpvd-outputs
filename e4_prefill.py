#!/usr/bin/env python3
"""E4 error taxonomy, automatic pre-fill. Every wrong output line and every missed gold drug of a system on test,
with the categories that can be decided from the saved slots; a seeded sample of each goes to a CSV for manual coding.

Wrong lines (output line that does not name its page's gold drug exactly):
  invented          no gold drug is aligned to the line
  not_in_list       the aligned gold drug is not in the drug list, so no listed name can be exactly right
  available         the gold name was among the page's candidate slots (some reading produced it) but was not output
  near_neighbour    gold and output are both listed and within 3 edits (confusable names)
  other             none of the above (manual: misread, illegible, ...)
Missed gold drugs (no output line aligned to them):
  not_in_list / available (dropped by keep/drop) / never_read (no slot or raw reading contains the name)
Flags on both: arabic (Arabic script in the gold name or the slot's raw readings).
Writes <outdir>/e4_summary.json, e4_wrong_sample.csv, e4_missed_sample.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from evaluate_real_fields_from_fulltext import name_key
from risk_control import build_lines
from rl_reward import _golds, _match

ARABIC = re.compile(r"[؀-ۿ]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v3_train.txt"))
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=200)
    args = parser.parse_args()
    listed = {name_key(l.strip()) for l in args.lexicon.open() if l.strip()}
    _, test, _, test_lines, annotations, _, _ = build_lines(args.dev_slots, args.test_slots)
    pages = {p["key"]: p for p in test}
    by_page = {}
    for r in test_lines:
        by_page.setdefault(r["key"], []).append(r)

    wrong, missed = [], []
    for key, page in pages.items():
        golds = _golds(annotations[key].get("medications") or [])
        lines = by_page.get(key, [])
        pairs, omissions, _ = _match(golds, [r["text"] for r in lines])
        aligned = {p.index: g for g, p, _ in pairs}
        slot_names = {name_key(s["name"]) for s in page["slots"]}
        raw = [name_key(x) for s in page["slots"] for x in s["raw_lines"]]

        def read_somewhere(gk):
            return gk in slot_names or any(gk and gk in x for x in raw)

        for j, r in enumerate(lines):
            if r["correct"]:
                continue
            slot = page["slots"][r["slot"]]
            pred =name_key(slot["name"]) if r["text"].startswith(slot["name"]) else name_key(r["text"])
            gold = aligned.get(j)
            arabic = bool(ARABIC.search(" ".join(slot["raw_lines"]) + (gold.medication_name if gold else "")))
            if gold is None:
                cat = "invented"
            else:
                gk = name_key(gold.medication_name)
                if gk not in listed:
                    cat = "not_in_list"
                elif gk in slot_names:
                    cat = "available"
                elif pred in listed and Levenshtein.distance(gk, pred) <= 3:
                    cat = "near_neighbour"
                else:
                    cat = "other"
            wrong.append({"key": key, "output": r["text"], "gold": gold.medication_name if gold else "",
                          "keep_p": round(r["p"], 3), "category": cat, "arabic": arabic,
                          "raw_readings": " | ".join(slot["raw_lines"][:5])})
        for g in omissions:
            gk = name_key(g.medication_name)
            cat = "not_in_list" if gk not in listed else ("available" if read_somewhere(gk) else "never_read")
            missed.append({"key": key, "gold": g.medication_name, "category": cat,
                           "arabic": bool(ARABIC.search(g.medication_name))})

    def dist(rows):
        n = len(rows); out = {"n": n}
        for c in sorted({r["category"] for r in rows}):
            k = sum(r["category"] == c for r in rows); out[c] = {"n": k, "share": round(k / n, 3)}
        out["arabic"] = round(sum(r["arabic"] for r in rows) / max(n, 1), 3)
        return out

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = {"wrong_lines": dist(wrong), "missed_gold": dist(missed)}
    (args.outdir / "e4_summary.json").write_text(json.dumps(summary, indent=1))
    rng = random.Random(0)
    for name, rows in (("wrong", wrong), ("missed", missed)):
        sample = rng.sample(rows, min(args.sample, len(rows)))
        with (args.outdir / f"e4_{name}_sample.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(sample[0]) + ["manual_category", "notes"])
            w.writeheader(); w.writerows(sample)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
