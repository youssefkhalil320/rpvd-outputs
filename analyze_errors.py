#!/usr/bin/env python3
"""Error analysis of the best system (8B RL, 9 answers -> search v2 -> vote k), traced per gold drug.

For each gold drug the final outcome (EXACT / FUZZY = read but wrong name / OM = missed) is explained by
the stage where it was lost:
  voting_dropped   the exact name is in >= 1 searched answer but not in the voted output
  search_broke     a raw answer had the exact name but search replaced it (and no searched answer has it)
  search_ranking   gold is in the lexicon and among the top-10 candidates of a raw line, but not chosen
  search_gate      gold is in the lexicon, the raw read is close (CER <= 0.3) but not in the top-10
  not_in_lexicon   gold is not in the lexicon and the best raw read is close (CER <= 0.3): search cannot help
  far_misread      some answer has a line for it (best raw CER in (0.3, 0.6]) - a perception error
  never_read       no answer has a line within CER 0.6 - the line was skipped or unreadable
Extra predicted lines (not exactly matching a gold drug) are classified too. Writes per-drug and
per-extra-line CSVs plus summary.json with slices (seen in train, list position, page size, length).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import evaluate_real_fields_from_fulltext as evaluator
from build_drug_lexicon import brand_part
from evaluate_real_fields_from_fulltext import best_pred_view, clean_pred_line, name_key, safe_cer
from rl_reward import _golds, _match
from search_v2 import Searcher
from search_vote import parse, vote
from vote_answers import drug_key

PARAMS = (0.1, 0.2, 0.5, 0.0)
K = 4


def candidate_rank(searcher: Searcher, line: str, gold_key: str) -> int | None:
    """1-based rank of the gold drug among search v2's scored candidates for this line (None = not in top-10)."""
    words = clean_pred_line(line).split()
    if not words:
        return None
    alpha, beta, _, _ = PARAMS
    numbers = set(re.findall(r"\d+(?:\.\d+)?", line))
    scored = {}
    for entry, distance, k in searcher.candidates(words):
        match = 1.0 if numbers & searcher.strengths.get(entry, set()) else 0.0
        score = distance - alpha * math.log1p(searcher.freq.get(entry, 0)) - beta * match
        scored[entry] = min(scored.get(entry, math.inf), score)
    ranked = sorted(scored, key=scored.get)
    for rank, entry in enumerate(ranked, 1):
        if name_key(entry) == gold_key:
            return rank
    return None


def best_read(lines: list[str], gold_name: str) -> tuple[float, str]:
    gold_key = name_key(gold_name)
    best = (1.0, "")
    for line in lines:
        cer = safe_cer(gold_key, name_key(best_pred_view(line, gold_name)))
        best = min(best, (cer, line))
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    evaluator.NAME_MATCH = "canonical"
    searcher = Searcher(Path("data/drug_lexicon_v2_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"),
                        Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                        Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    lexicon_keys = {name_key(e) for e in searcher.lexicon}
    external_keys = {name_key(l.strip()) for l in Path("data/drug_lexicon_v2_external.txt").read_text().splitlines() if l.strip()}
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    split = json.loads(Path("normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
    train_keys = Counter(name_key(m.get("medication_name") or "") for k in split["train"]
                         for m in annotations[k].get("medications") or [])

    drugs, extras = [], []
    for line in args.samples.read_text().splitlines():
        row = json.loads(line)
        raw = [parse(t) for t in [row["greedy"]] + row["samples"]]
        searched = [None if a is None else searcher.process_record(a, PARAMS) for a in raw]
        final = vote(searched, K)
        golds = _golds(annotations[row["key"]].get("medications") or [])
        pairs, omissions, insertions = _match(golds, final)
        outcome = {g.index: ("EXACT" if kind == "EXACT" else "FUZZY", p.line) for g, p, kind in pairs}
        raw_lines = [l for a in raw if a for l in a]
        all_searched = [l for a in searched if a for l in a]
        for position, g in enumerate(golds):
            key = name_key(g.medication_name)
            result, pred = outcome.get(g.index, ("OM", ""))
            cer_any, raw_line = best_read(raw_lines, g.medication_name)
            cer_greedy, _ = best_read(raw[0] or [], g.medication_name)
            support = sum(1 for a in searched if a and any(
                name_key(best_pred_view(l, g.medication_name)) == key for l in a))
            raw_exact = cer_any == 0.0
            in_lex = key in lexicon_keys
            rank = candidate_rank(searcher, raw_line, key) if raw_line and in_lex else None
            if result == "EXACT":
                cause = "correct"
            elif support >= 1:
                cause = "voting_dropped"
            elif raw_exact:
                cause = "search_broke"
            elif in_lex and rank is not None:
                cause = "search_ranking"
            elif in_lex and cer_any <= 0.3:
                cause = "search_gate"
            elif not in_lex and cer_any <= 0.3:
                cause = "not_in_lexicon"
            elif cer_any <= 0.6:
                cause = "far_misread"
            else:
                cause = "never_read"
            drugs.append({"image": row["key"], "gold": g.medication_name, "gold_key": key, "outcome": result,
                          "cause": cause, "final_line": pred, "best_raw_line": raw_line,
                          "best_raw_cer": round(cer_any, 3), "greedy_raw_cer": round(cer_greedy, 3),
                          "searched_support": support, "in_lexicon": in_lex, "in_external_list": key in external_keys,
                          "candidate_rank": rank, "train_count": train_keys.get(key, 0), "position": position,
                          "page_drugs": len(golds), "name_len": len(key),
                          "answers_lines_median": sorted(len(a) for a in raw if a)[len([a for a in raw if a]) // 2] if any(raw) else 0})
        exact_preds = {p.index for g, p, kind in pairs if kind == "EXACT"}
        fuzzy_preds = {p.index: g.medication_name for g, p, kind in pairs if kind != "EXACT"}
        keys_seen = Counter(drug_key(l) for l in final)
        for index, text in enumerate(final):
            if index in exact_preds:
                continue
            k = name_key(clean_pred_line(text).split()[0]) if clean_pred_line(text) else ""
            first = brand_part(clean_pred_line(text))
            kind = ("duplicate" if keys_seen[drug_key(text)] > 1 else
                    "real_drug" if name_key(first) in external_keys or any(name_key(" ".join(clean_pred_line(text).split()[:n])) in external_keys for n in (1, 2, 3)) else
                    "non_drug_or_unknown")
            support = sum(1 for a in searched if a and drug_key(text) in {drug_key(l) for l in a})
            extras.append({"image": row["key"], "line": text, "type": "wrong_name" if index in fuzzy_preds else "inserted",
                           "gold_it_replaced": fuzzy_preds.get(index, ""), "kind": kind, "support": support,
                           "page_drugs": len(golds), "page_pred_lines": len(final)})

    for name, rows in (("per_drug.csv", drugs), ("extra_lines.csv", extras)):
        with (args.outdir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def dist(rows, field="cause"):
        c = Counter(r[field] for r in rows)
        return {k: {"n": v, "pct": round(100 * v / len(rows), 1)} for k, v in c.most_common()}

    def slice_by(fn):
        groups = defaultdict(list)
        for r in drugs:
            groups[fn(r)].append(r)
        return {k: {"n": len(v), "exact_pct": round(100 * sum(r["outcome"] == "EXACT" for r in v) / len(v), 1),
                    "missed_pct": round(100 * sum(r["outcome"] == "OM" for r in v) / len(v), 1)}
                for k, v in sorted(groups.items())}

    summary = {
        "gold_drugs": len(drugs), "outcome": dist(drugs, "outcome"), "cause": dist(drugs),
        "cause_by_outcome": {o: dist([r for r in drugs if r["outcome"] == o]) for o in ("FUZZY", "OM")},
        "voting_dropped_support": dict(Counter(r["searched_support"] for r in drugs if r["cause"] == "voting_dropped")),
        "search_ranking_rank": dict(Counter(r["candidate_rank"] for r in drugs if r["cause"] == "search_ranking")),
        "extra_lines": {"n": len(extras), "type": dist(extras, "type"), "kind": dist(extras, "kind"),
                        "support": dict(sorted(Counter(r["support"] for r in extras).items()))},
        "slices": {
            "seen_in_train": slice_by(lambda r: "unseen" if r["train_count"] == 0 else "1-2" if r["train_count"] <= 2 else "3+"),
            "in_lexicon": slice_by(lambda r: r["in_lexicon"]),
            "position": slice_by(lambda r: str(min(r["position"], 5)) + ("+" if r["position"] >= 5 else "")),
            "page_drugs": slice_by(lambda r: "1" if r["page_drugs"] == 1 else "2-3" if r["page_drugs"] <= 3 else "4-5" if r["page_drugs"] <= 5 else "6+"),
            "name_len": slice_by(lambda r: "<=5" if r["name_len"] <= 5 else "6-9" if r["name_len"] <= 9 else "10+"),
            "model_lines_vs_gold": slice_by(lambda r: "fewer" if r["answers_lines_median"] < r["page_drugs"] else "same" if r["answers_lines_median"] == r["page_drugs"] else "more"),
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
