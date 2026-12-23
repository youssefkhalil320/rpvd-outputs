#!/usr/bin/env python3
"""pass@k of drug reading, per gold drug, from n sampled answers per page (sample_n_answers.py --n 128).

For every gold drug, c = number of the n samples containing a line whose name matches it exactly (canonical
matching), counted twice: on the raw answer and after search v2 (dev-chosen settings). pass@k uses the unbiased
estimator 1 - C(n-c, k) / C(n, k), averaged over gold drugs (= drug recall@k: the chance that at least one of
k samples reads the drug right). Also reported: page pass@k (every drug of the page right in one sample),
mean answer length, and the share of drugs never read right in any sample (the reading gap that no
reranker, voter or verifier can close).
"""

from __future__ import annotations

import argparse
import glob
import json
from math import comb
from pathlib import Path

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import best_pred_view, name_key
from rl_reward import _golds
from search_v2 import Searcher
from search_vote import parse

KS = [1, 2, 4, 8, 16, 32, 64, 128]
PARAMS = (0.1, 0.2, 0.5, 0.0)


def pass_at_k(n: int, c: int, k: int) -> float:
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def hits(golds, lines: list[str] | None) -> set[int]:
    found = set()
    for g in golds:
        gk = name_key(g.medication_name)
        if lines and any(name_key(best_pred_view(l, g.medication_name)) == gk for l in lines):
            found.add(g.index)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="name=glob of sample shards")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v3_train.txt"))
    args = parser.parse_args()
    evaluator.NAME_MATCH = "canonical"
    searcher = Searcher(args.lexicon, Path("data/external/eg-drugs/eg_drugs.csv"),
                        Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                        Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    result = {}
    for spec in args.runs:
        name, pattern = spec.split("=", 1)
        rows = [json.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f) if l.strip()]
        per = {"raw": {k: [] for k in KS}, "search": {k: [] for k in KS}}
        page = {"raw": {k: [] for k in KS}, "search": {k: [] for k in KS}}
        never = {"raw": 0, "search": 0}
        drugs = lengths = answers = invalid = 0
        greedy = {"raw": 0, "search": 0}
        for row in rows:
            golds = _golds(annotations[row["key"]].get("medications") or [])
            if not golds:
                continue
            samples = [parse(t) for t in row["samples"]]
            n = len(samples)
            invalid += sum(s is None for s in samples)
            lengths += sum(len(s) for s in samples if s); answers += sum(s is not None for s in samples)
            g_raw = parse(row["greedy"])
            for mode in ("raw", "search"):
                proc = (lambda a: a) if mode == "raw" else (lambda a: None if a is None else searcher.process_record(a, PARAMS))
                found = [hits(golds, proc(s)) for s in samples]
                greedy[mode] += len(hits(golds, proc(g_raw)))
                full = sum(len(f) == len(golds) for f in found)
                for k in [k for k in KS if k <= n]:
                    page[mode][k].append(pass_at_k(n, full, k))
                for g in golds:
                    c = sum(g.index in f for f in found)
                    never[mode] += c == 0
                    for k in [k for k in KS if k <= n]:
                        per[mode][k].append(pass_at_k(n, c, k))
            drugs += len(golds)
        result[name] = {
            "pages": len(rows), "drugs": drugs, "samples_per_page": n, "invalid_json_pct": round(100 * invalid / max(1, n * len(rows)), 2),
            "mean_lines_per_answer": round(lengths / max(answers, 1), 2),
            "greedy_recall": {m: round(100 * greedy[m] / drugs, 1) for m in greedy},
            "drug_pass_at_k": {m: {k: round(100 * sum(v) / len(v), 1) for k, v in per[m].items() if v} for m in per},
            "page_pass_at_k": {m: {k: round(100 * sum(v) / len(v), 1) for k, v in page[m].items() if v} for m in page},
            "never_read_right_pct": {m: round(100 * never[m] / drugs, 1) for m in never},
        }
        print(name, json.dumps(result[name]), flush=True)
    args.output.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
