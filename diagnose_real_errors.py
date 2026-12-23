#!/usr/bin/env python3
"""Break down real-prescription errors of a full-text prediction file.

Uses the same normalisation and gold/pred alignment as
evaluate_real_fields_from_fulltext.py, then reports:
  1. over/under-prediction per image,
  2. a heuristic category for every inserted (unmatched) predicted line,
  3. the name-CER distribution of aligned pairs,
  4. what lexicon snapping against egy_drugs_db.txt would do to exact-name recall.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from evaluate_real_fields_from_fulltext import (
    Gold, Pred, align, clean_pred_line, exact_pairs, load_rows, norm,
    predicted_name_view, present, safe_cer,
)

# Tokens that describe form/strength/units rather than a product name.
NON_NAME_TOKENS = {
    "TAB", "TABS", "TABLET", "TABLETS", "CAP", "CAPS", "CAPSULE", "CAPSULES", "SYR", "SYRUP",
    "SUSP", "SUSPENSION", "AMP", "AMPS", "AMPOULE", "VIAL", "INJ", "INJECTION", "CREAM", "OINT",
    "OINTMENT", "GEL", "DROPS", "DROP", "EYE", "EAR", "NASAL", "SPRAY", "SACHET", "SACHETS", "SUPP",
    "EFF", "EFFERV", "LOTION", "SOLUTION", "SOL", "MG", "ML", "GM", "G", "MCG", "IU", "UNITS",
    "ORAL", "IM", "IV", "SC", "FORTE", "PLUS", "ES", "XR", "SR", "MR", "CR", "DS", "BOX", "PACK",
}
INSTRUCTION_RE = re.compile(
    r"\b(TIMES?|DAILY|DAY|DAYS|EVERY|HOURS?|HRS?|BEFORE|AFTER|MEALS?|MORNING|NIGHT|EVENING|"
    r"BED|BEDTIME|WEEKS?|MONTHS?|UNTIL|WHEN|NEEDED|PRN|BID|TID|QID|OD|STAT|APPLY|TAKE|USE|"
    r"ONCE|TWICE|\d+\s*X\s*\d+|X\s*\d+|\d+\s*X)\b"
)
TEMPLATE_RE = re.compile(
    r"\b(DR|DOCTOR|CLINIC|HOSPITAL|CENTER|CENTRE|TEL|MOB|MOBILE|PHONE|DATE|NAME|AGE|"
    r"CONSULTANT|PROFESSOR|PROF|LECTURER|MD|PHD|MSC|FACULTY|UNIVERSITY|SIGNATURE|RX|ADDRESS|"
    r"STREET|FLOOR|APPOINTMENT|SPECIALIST|DEPARTMENT)\b"
)
ARABIC_RE = re.compile(r"[؀-ۿ]")
CER_BUCKETS = [(0.0, 0.0, "0 (exact)"), (0.0, 0.10, "(0, 0.10]"), (0.10, 0.20, "(0.10, 0.20]"),
               (0.20, 0.34, "(0.20, 0.34]"), (0.34, 0.50, "(0.34, 0.50]"),
               (0.50, 0.70, "(0.50, 0.70]"), (0.70, 99.0, "> 0.70 / omitted")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, action="append",
                        help="Prediction JSONL; repeat to compare models")
    parser.add_argument("--name", action="append", help="Display name per --input")
    parser.add_argument("--lexicon", type=Path, default=Path("egy_drugs_db.txt"))
    parser.add_argument("--name-cer-threshold", type=float, default=0.70)
    parser.add_argument("--snap-thresholds", default="0.20,0.30,0.40")
    parser.add_argument("--sample-insertions", type=int, default=100)
    parser.add_argument("--outdir", type=Path, default=Path("outputs/real_error_diagnosis"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def name_tokens(line: str) -> list[str]:
    return [t for t in clean_pred_line(line).split()
            if len(t) >= 3 and t.isalpha() and t not in NON_NAME_TOKENS]


def classify_insertion(pred: Pred, preds: list[Pred], matched_pred_idx: set[int],
                       leftover_golds: list[Gold], lexicon: list[str]) -> dict[str, Any]:
    """Assign one category, in priority order, to an unmatched predicted line."""
    raw = pred.line
    clean = clean_pred_line(raw)
    first = clean.split()[0] if clean else ""
    best_left = min((safe_cer(norm(g.medication_name), predicted_name_view(raw, g.medication_name))
                     for g in leftover_golds), default=None)
    lex = process.extractOne(first, lexicon, scorer=Levenshtein.normalized_distance) if first else None
    info = {"raw": raw, "best_cer_to_leftover_gold": best_left,
            "lexicon_match": lex[0] if lex else "", "lexicon_cer": lex[1] if lex else None}
    own_name = " ".join(name_tokens(raw))
    earlier = [" ".join(name_tokens(p.line)) for p in preds if p.index < pred.index]
    if own_name and any(e and safe_cer(own_name, e) <= 0.25 for e in earlier):
        return {**info, "category": "duplicate"}
    if ARABIC_RE.search(raw):
        return {**info, "category": "arabic_text"}
    if TEMPLATE_RE.search(norm(raw)):
        return {**info, "category": "doctor_or_template_text"}
    if INSTRUCTION_RE.search(norm(raw)):
        return {**info, "category": "dosage_instruction"}
    if not name_tokens(raw):
        adjacent = (pred.index - 1 in matched_pred_idx) or (pred.index + 1 in matched_pred_idx)
        return {**info, "category": "split_fragment" if adjacent else "fragment_no_name"}
    if leftover_golds:
        return {**info, "category": "misread_of_omitted_gold"}
    return {**info, "category": "extra_name_no_gold_left"}


LEADING_MARKER_RE = re.compile(r"^(R\d*|[A-Z]|\d+)$")


def strip_leading_markers(line: str) -> str:
    """Drop leading Rx markers, single letters and bare numbers, keeping at least one word."""
    words = clean_pred_line(line).split()
    while len(words) > 1 and LEADING_MARKER_RE.match(words[0]):
        words.pop(0)
    return " ".join(words)


_SNAP_CACHE: dict[str, tuple[float, int, str] | None] = {}


def best_lexicon_prefix(line: str, lexicon: list[str]) -> tuple[float, int, str] | None:
    """Closest lexicon entry to the leading 1-3 words: (normalised distance, k, entry)."""
    if line in _SNAP_CACHE:
        return _SNAP_CACHE[line]
    words = clean_pred_line(line).split()
    best: tuple[float, int, str] | None = None
    for k in (1, 2, 3):
        if len(words) < k:
            break
        match = process.extractOne(" ".join(words[:k]), lexicon,
                                   scorer=Levenshtein.normalized_distance)
        if match and (best is None or match[1] < best[0] or (match[1] == best[0] and k > best[1])):
            best = (match[1], k, match[0])
    _SNAP_CACHE[line] = best
    return best


def snap_line(line: str, lexicon: list[str], threshold: float) -> str:
    """Replace the leading 1-3 words by the closest lexicon entry if close enough."""
    best = best_lexicon_prefix(line, lexicon)
    if best is None or best[0] > threshold:
        return line
    return " ".join([best[2]] + clean_pred_line(line).split()[best[1]:])


def analyse(path: Path, lexicon: list[str], args: argparse.Namespace) -> dict[str, Any]:
    records = load_rows(path)
    count_delta = Counter()
    excess_lines = 0
    missing_lines = 0
    insertions: list[dict[str, Any]] = []
    pair_cers: list[float] = []
    pair_edits: list[int] = []
    gold_total = pred_total = errors = 0
    snap_thresholds = [float(t) for t in args.snap_thresholds.split(",")]
    post_exact = Counter()
    snap_changed = Counter()
    lexicon_set = set(lexicon)
    gold_in_lexicon = 0
    per_image: dict[str, dict[str, int]] = {}

    for record in records:
        key = record["key"]
        errors += bool(record.get("error"))
        golds = [Gold(key, i, str(m.get("medication_name") or ""), "", "", "")
                 for i, m in enumerate(record.get("gold_medications", []))
                 if isinstance(m, dict) and present(m.get("medication_name"))]
        preds = [Pred(key, i, line.strip()) for i, line in enumerate(record.get("full_text", []))
                 if isinstance(line, str) and line.strip()]
        gold_total += len(golds)
        pred_total += len(preds)
        gold_in_lexicon += sum(norm(g.medication_name) in lexicon_set for g in golds)
        delta = len(preds) - len(golds)
        count_delta["over" if delta > 0 else "under" if delta < 0 else "equal"] += 1
        excess_lines += max(0, delta)
        missing_lines += max(0, -delta)

        pairs, gold_left, pred_left = exact_pairs(golds, preds)
        fuzzy, omissions, inserted = align(gold_left, pred_left, args.name_cer_threshold)
        matched = pairs + fuzzy
        for gold, pred, _ in matched:
            g = norm(gold.medication_name)
            p = predicted_name_view(pred.line, gold.medication_name)
            pair_cers.append(safe_cer(g, p))
            pair_edits.append(Levenshtein.distance(g, p))
        pair_cers.extend([99.0] * len(omissions))
        matched_idx = {pred.index for _, pred, _ in matched}
        for pred in inserted:
            item = classify_insertion(pred, preds, matched_idx, omissions, lexicon)
            item["key"] = key
            item["gold_names"] = [g.medication_name for g in golds]
            item["pred_lines"] = [p.line for p in preds]
            insertions.append(item)
        per_image[key] = {"exact": len(pairs), "gold": len(golds), "pred": len(preds),
                          "ins": len(inserted), "om": len(omissions)}

        stripped = [Pred(key, p.index, strip_leading_markers(p.line)) for p in preds]
        post_exact["strip_markers"] += len(exact_pairs(golds, stripped)[0])
        for t in snap_thresholds:
            snapped = [Pred(key, p.index, snap_line(p.line, lexicon, t)) for p in preds]
            snap_changed[t] += sum(s.line != p.line for s, p in zip(snapped, preds))
            post_exact[f"snap_{t}"] += len(exact_pairs(golds, snapped)[0])
            both = [Pred(key, p.index, snap_line(p.line, lexicon, t)) for p in stripped]
            post_exact[f"strip_markers+snap_{t}"] += len(exact_pairs(golds, both)[0])

    buckets = Counter()
    for c in pair_cers:
        for lo, hi, label in CER_BUCKETS:
            if (lo == hi == c) or (lo < c <= hi if lo != hi else False):
                buckets[label] += 1
                break
    edit_buckets = Counter(min(e, 4) for e in pair_edits)
    exact_now = sum(v["exact"] for v in per_image.values())
    return {
        "path": str(path), "images": len(records), "schema_errors": errors,
        "gold": gold_total, "pred": pred_total,
        "images_over_equal_under": dict(count_delta),
        "excess_lines_over_images": excess_lines, "missing_lines_under_images": missing_lines,
        "exact": exact_now,
        "precision": exact_now / pred_total if pred_total else 0.0,
        "recall": exact_now / gold_total if gold_total else 0.0,
        "insertions": len(insertions),
        "insertion_categories": dict(Counter(i["category"] for i in insertions).most_common()),
        "insertions_lexicon_hit_le_0.2": sum(
            1 for i in insertions if i["lexicon_cer"] is not None and i["lexicon_cer"] <= 0.2),
        "name_cer_buckets_all_gold": {label: buckets[label] for _, _, label in CER_BUCKETS},
        "edit_distance_of_aligned_pairs": {("4+" if k == 4 else str(k)): edit_buckets[k]
                                           for k in sorted(edit_buckets)},
        "gold_names_exactly_in_lexicon": gold_in_lexicon,
        "postprocess_exact_matches": dict(post_exact),
        "lexicon_snap_lines_changed": {str(t): snap_changed[t] for t in snap_thresholds},
        "_insertions": insertions, "_per_image": per_image,
    }


def main() -> int:
    args = parse_args()
    names = args.name or [p.stem for p in args.input]
    if len(names) != len(args.input):
        raise ValueError("Give one --name per --input")
    lexicon = sorted({norm(line) for line in args.lexicon.read_text(encoding="utf-8").splitlines()
                      if norm(line)})
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    summary = {}
    for name, path in zip(names, args.input):
        result = analyse(path, lexicon, args)
        insertions = result.pop("_insertions")
        per_image = result.pop("_per_image")
        summary[name] = result
        with (args.outdir / f"{name}_insertions.jsonl").open("w", encoding="utf-8") as handle:
            for item in insertions:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        sample = rng.sample(insertions, min(args.sample_insertions, len(insertions)))
        with (args.outdir / f"{name}_insertion_sample.jsonl").open("w", encoding="utf-8") as handle:
            for item in sample:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        (args.outdir / f"{name}_per_image.json").write_text(json.dumps(per_image), encoding="utf-8")
        print(f"== {name}")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    summary["_lexicon_size"] = len(lexicon)
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
