#!/usr/bin/env python3
"""One scoring protocol for every system (zero-shot VLMs, OCR pipelines, our readers): single greedy reading.

1. Parse: the same robust parser for every model. <think> blocks and code fences are removed; when the JSON
   is invalid (typically a repetition loop cut at the token limit) the complete strings of the full_text
   array are recovered. Consecutive identical lines are collapsed to one (a loop is one reading, not many).
2. raw: the parsed lines, scored as they are.
3. search: search v2 over list v3 (the same search and list as our system). Its parameters (alpha, beta,
   threshold, margin) are chosen on THIS system's dev predictions; with --keep-only-snapped (OCR output,
   which contains every printed and handwritten line) lines that do not match a list entry are dropped,
   and that choice is also made on dev. The dev-chosen setting is applied once to test.
Test is scored on the original gold (with bootstrap CI).
Writes <outdir>/<system>/result.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

from collections import Counter

from postprocess_predictions import merge_fragments, strip_leading_markers
from qwen3vl_extract_synthpres import extract_fulltext_object
from search_v2 import Searcher

THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S)
STRING_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


def unescape(s: str) -> str:
    """A salvaged JSON string body -> text; an invalid escape (e.g. a stray backslash) keeps the raw string."""
    if "\\" not in s:
        return s
    try:
        return json.loads(f'"{s}"')
    except json.JSONDecodeError:
        return s


def robust_parse(raw: str) -> tuple[list[str], str]:
    """Lines and how they were obtained: 'json', 'salvaged' or 'failed'."""
    text = THINK_RE.sub("", raw or "").strip()
    try:
        lines, how = [m["full_text"] for m in extract_fulltext_object(text)["medicines"]], "json"
    except Exception:
        start = text.find("full_text")
        found = STRING_RE.findall(text[text.find("[", start) + 1:]) if start >= 0 and "[" in text[start:] else []
        lines = [unescape(s) for s in found]
        lines, how = [l.strip() for l in lines if l.strip()], "salvaged" if found else "failed"
    out = []
    for line in lines:
        if not out or line != out[-1]:
            out.append(line)
    return out, how


def load(path: Path, field: str) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if field == "lines":  # already a list of lines (OCR output)
                lines, how = [l for l in r.get("full_text") or [] if isinstance(l, str) and l.strip()], "lines"
            else:
                lines, how = robust_parse(r.get(field) or "")
            rows.append({"key": r["key"], "image_filename": r["image_filename"],
                         "gold_medications": r.get("gold_medications", []), "full_text": lines, "parse": how})
    return rows


def write(rows: list[dict], path: Path) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def evaluate(path: Path, split: str, outdir: Path, bootstrap: int, annotations: str | None = None) -> dict:
    extra = ["--annotations", annotations] if annotations else []
    subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path), "--outdir", str(outdir),
                    "--gold-from-annotations", "--name-match", "canonical", *extra,
                    "--safety-lexicon", "data/drug_lexicon_v2_external.txt", "--synth-data-dir", "data/SynthPresMerged",
                    "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json", "--split", split,
                    "--bootstrap", str(bootstrap), "--seed", "42"], check=True, stdout=subprocess.DEVNULL)
    r = json.loads((outdir / "results.json").read_text())
    o = r["overall"]
    out = {"f1": o["name_f1"], "precision": o["name_precision"], "recall": o["name_recall"],
           "wrong_drug": o["safety"]["wrong_real_drug_per_predicted_line"]}
    if bootstrap > 1:
        out["f1_ci"] = r["bootstrap_95_ci"]["name_f1"]
    return out


def searched(searcher: Searcher, rows: list[dict], params, keep_only: bool) -> list[dict]:
    out = []
    for r in rows:
        lines = [strip_leading_markers(l) for l in r["full_text"]]
        items = merge_fragments([l for l in lines if l], Counter())
        new = []
        for item in items:
            text, snapped = searcher.snap_line(item["text"], *params)
            if snapped or not keep_only:
                new.append(text)
        out.append({**r, "full_text": new})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--field", default="raw_response",
                        help="raw_response (zero-shot / reader files), greedy (sample files) or lines (OCR)")
    parser.add_argument("--keep-only-snapped", choices=("no", "yes", "tune"), default="no")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/fair_compare"))
    args = parser.parse_args()
    out = args.outdir / args.system
    out.mkdir(parents=True, exist_ok=True)
    dev, test = load(args.dev, args.field), load(args.test, args.field)
    result = {"system": args.system, "dev_pages": len(dev), "test_pages": len(test),
              "parse": {s: {h: sum(r["parse"] == h for r in rows) for h in ("json", "salvaged", "failed", "lines")}
                        for s, rows in (("dev", dev), ("test", test))}}
    result["raw"] = {"dev": evaluate(write(dev, out / "dev_raw.jsonl"), "dev", out / "dev_raw_eval", 1),
                     "test": evaluate(write(test, out / "test_raw.jsonl"), "test", out / "test_raw_eval", 1000)}
    searcher = Searcher(Path("data/drug_lexicon_v3_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"),
                        Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                        Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    keeps = {"no": [False], "yes": [True], "tune": [False, True]}[args.keep_only_snapped]
    grid = []
    for keep, alpha, beta, threshold, margin in itertools.product(keeps, [0, 0.02, 0.05], [0, 0.05, 0.1],
                                                                  [0.3, 0.4, 0.5], [0, 0.03, 0.08]):
        params = (alpha, beta, threshold, margin)
        path = write(searched(searcher, dev, params, keep), out / "dev_search.jsonl")
        grid.append({"params": list(params), "keep_only_snapped": keep, **evaluate(path, "dev", out / "dev_search_eval", 1)})
    best = max(grid, key=lambda g: g["f1"])
    path = write(searched(searcher, test, tuple(best["params"]), best["keep_only_snapped"]), out / "test_search.jsonl")
    result["search"] = {"chosen_on_dev": best,
                        "test": evaluate(path, "test", out / "test_search_eval", 1000)}
    (out / "dev_grid.json").write_text(json.dumps(grid, indent=1))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("system", "parse")}),
          f"raw test {100 * result['raw']['test']['f1']:.1f} | search test {100 * result['search']['test']['f1']:.1f}"
          f" (dev {100 * best['f1']:.1f}) wrong {100 * result['search']['test']['wrong_drug']:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
