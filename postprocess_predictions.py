#!/usr/bin/env python3
"""Clean full-text predictions without looking at gold.

Steps, in order:
  1. strip leading Rx markers / single letters / bare numbers (`R1 PLAVIX` -> `PLAVIX`);
  2. fragments: a line with no name token is either an instruction (`1 X 2`) and dropped,
     or a dose/form fragment (`20 MG`) and appended to the previous medication line
     (or prepended to the next one when it opens the page);
  3. snap the leading 1-3 words to the closest lexicon entry within --snap-threshold.
Every output line keeps its source lines and snap distance in `postprocess`, so a
forced lexicon match can be told apart from a confident read. Duplicates are kept.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from diagnose_real_errors import (
    INSTRUCTION_RE, best_lexicon_prefix, name_tokens, strip_leading_markers,
)
from evaluate_real_fields_from_fulltext import clean_pred_line, norm


def merge_fragments(lines: list[str], stats: Counter) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    pending: list[str] = []  # fragments seen before the first medication line
    for line in lines:
        if name_tokens(line):
            merged.append({"text": " ".join(pending + [line]), "source_lines": pending + [line]})
            stats["fragments_prepended"] += len(pending)
            pending = []
        elif INSTRUCTION_RE.search(norm(line)):
            stats["instructions_dropped"] += 1
        elif merged:
            merged[-1]["text"] += " " + line
            merged[-1]["source_lines"].append(line)
            stats["fragments_appended"] += 1
        else:
            pending.append(line)
    if pending:  # a page made only of fragments: keep them as they are
        merged.extend({"text": line, "source_lines": [line]} for line in pending)
        stats["fragments_kept"] += len(pending)
    return merged


def snap(item: dict[str, Any], lexicon: list[str], threshold: float) -> dict[str, Any]:
    best = best_lexicon_prefix(item["text"], lexicon) if threshold >= 0 else None
    item["snap"] = None
    if best is not None and best[0] <= threshold:
        words = clean_pred_line(item["text"]).split()
        read = " ".join(words[: best[1]])
        if read != best[2]:
            item["snap"] = {"read": read, "lexicon": best[2], "distance": round(best[0], 4)}
            item["text"] = " ".join([best[2]] + words[best[1]:])
    return item


def load_lexicon(path: Path) -> list[str]:
    return sorted({norm(line) for line in path.read_text(encoding="utf-8").splitlines() if norm(line)})


def postprocess_lines(lines: list[str], lexicon: list[str], snap_threshold: float,
                      stats: Counter | None = None, strip_markers: bool = True,
                      merge: bool = True) -> list[dict[str, Any]]:
    """One image's predicted lines -> post-processed items ({text, source_lines, snap})."""
    stats = Counter() if stats is None else stats
    lines = [line for line in lines if isinstance(line, str) and line.strip()]
    stats["input_lines"] += len(lines)
    if strip_markers:
        lines = [strip_leading_markers(line) for line in lines]
        lines = [line for line in lines if line]
    items = (merge_fragments(lines, stats) if merge
             else [{"text": line, "source_lines": [line]} for line in lines])
    items = [snap(item, lexicon, snap_threshold) for item in items]
    stats["snapped"] += sum(item["snap"] is not None for item in items)
    stats["output_lines"] += len(items)
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lexicon", type=Path, default=Path("egy_drugs_db.txt"))
    parser.add_argument("--snap-threshold", type=float, default=0.3,
                        help="Max normalised edit distance for snapping; negative disables it")
    parser.add_argument("--no-strip-markers", action="store_true")
    parser.add_argument("--no-merge-fragments", action="store_true")
    args = parser.parse_args()
    lexicon = load_lexicon(args.lexicon)
    stats: Counter = Counter()
    with args.input.open(encoding="utf-8") as src, args.output.open("w", encoding="utf-8") as dst:
        for raw in src:
            if not raw.strip():
                continue
            record = json.loads(raw)
            items = postprocess_lines(record.get("full_text", []), lexicon, args.snap_threshold, stats,
                                      strip_markers=not args.no_strip_markers,
                                      merge=not args.no_merge_fragments)
            record["full_text_raw"] = record.get("full_text", [])
            record["full_text"] = [item["text"] for item in items]
            record["postprocess"] = items
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(dict(stats)), f"-> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
