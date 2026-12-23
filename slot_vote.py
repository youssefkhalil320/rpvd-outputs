#!/usr/bin/env python3
"""Slot voting: the 9 answers of a page are aligned into slots (one slot = one prescription line), and
each slot's drug name is chosen from candidate scores pooled over all of its answers.

Per answer line: markers stripped, fragments merged, and the line is matched against the lexicon
(top-10 per 1-3 leading words, as search v2). Lines of different answers join the same slot when
they snap to the same lexicon entry, or when their leading words are within --cluster CER; one
line per answer per slot, greedy answer first. For a slot, every candidate entry e gets
    pooled(e) = mean over the slot's lines of min_k normdist(first k words, e)
                - alpha * log1p(train frequency) - beta * strength match
and the best entry replaces the leading words of the slot's most frequent line if its mean distance
is <= threshold; otherwise the slot keeps its most frequent raw line. Kept slots: support >= k (or a
keep/drop classifier, slot_decide.py). The final list drops lines whose name duplicates a stronger slot.

`tune` sweeps (alpha, beta, threshold, cluster, k) on dev with in-process scoring (the evaluator's
canonical matching), then writes the slots of dev and test for the chosen setting to --outdir.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import NAME_NOISE, clean_pred_line, name_key, safe_cer
from postprocess_predictions import merge_fragments, strip_leading_markers
from rl_reward import _golds, _match
from search_v2 import Searcher
from search_vote import parse

ROOT = Path(__file__).resolve().parent


@dataclass
class Line:
    answer: int
    position: int
    text: str
    words: list[str]
    lead: str          # name key of the raw leading words (noise stripped)
    entry: str | None  # search v2 snap of this line alone
    snapped: str = ""  # the line after search v2 alone


@dataclass
class Slot:
    lines: list[Line] = field(default_factory=list)
    name: str = ""
    text: str = ""
    features: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)


def lead_key(words: list[str]) -> str:
    kept = [w for w in words[:3] if not NAME_NOISE.fullmatch(w) and not re.search(r"\d", w)]
    return name_key(" ".join(kept[:2])) if kept else ""


class SlotVoter:
    def __init__(self, searcher: Searcher, pool: bool = True):
        self.s = searcher
        self.pool = pool
        self.lexicon_set = set(searcher.lexicon)
        self.distance_cache: dict[tuple[str, str], tuple[float, int]] = {}

    def lines(self, answer: list[str], index: int, params) -> list[Line]:
        raw = [strip_leading_markers(l) for l in answer if isinstance(l, str) and l.strip()]
        out = []
        for position, item in enumerate(merge_fragments([l for l in raw if l], Counter())):
            text = item["text"]
            words = clean_pred_line(text).split()
            if not words:
                continue
            snapped, changed = self.s.snap_line(text, *params)
            entry = None
            swords = clean_pred_line(snapped).split()
            for k in (3, 2, 1):
                if len(swords) >= k and " ".join(swords[:k]) in self.lexicon_set:
                    entry = " ".join(swords[:k]); break
            out.append(Line(index, position, text, words, lead_key(words), entry, snapped))
        return out

    def distance(self, words: list[str], entry: str) -> tuple[float, int]:
        key = (" ".join(words[:3]), entry)
        if key not in self.distance_cache:
            self.distance_cache[key] = min((Levenshtein.normalized_distance(" ".join(words[:k]), entry), k)
                                           for k in range(1, min(3, len(words)) + 1))
        return self.distance_cache[key]

    def finish(self, slot: Slot, params, n_answers: int, feature_lines: list[Line] | None = None) -> None:
        """Candidates (pooled over all of the slot's lines), name/text and features. Naming and features use
        feature_lines when given (e.g. only the page readings of a multi-view slot), else all lines."""
        alpha, beta, threshold, _ = params
        all_lines = slot.lines
        named = feature_lines or slot.lines
        pool = {}
        for line in all_lines:
            for entry, _, _ in self.s.candidates(line.words):
                pool[entry] = None
        numbers = set()
        for line in named:
            numbers |= set(re.findall(r"\d+(?:\.\d+)?", line.text))
        scored = []
        for entry in pool:
            dists = [self.distance(l.words, entry)[0] for l in named]
            mean = sum(dists) / len(dists)
            match = 1.0 if numbers & self.s.strengths.get(entry, set()) else 0.0
            scored.append((mean - alpha * math.log1p(self.s.freq.get(entry, 0)) - beta * match, mean, entry, match))
        scored.sort()
        texts = Counter(l.text for l in named)
        rep = max(named, key=lambda l: (texts[l.text], -l.answer))
        slot.candidates = [{"entry": e, "score": round(s, 4), "dist": round(d, 4)} for s, d, e, _ in scored[:10]]
        if scored and scored[0][1] <= threshold:
            _, mean, entry, match = scored[0]
            k = self.distance(rep.words, entry)[1]
            slot.name, slot.text = entry, " ".join([entry] + rep.words[k:])
        else:
            mean, match = (scored[0][1], scored[0][3]) if scored else (1.0, 0.0)
            slot.name, slot.text = rep.lead, rep.text
        if not self.pool:  # per-line search v2, majority snapped text
            snapped_texts = Counter(l.snapped for l in named)
            slot.text = max(named, key=lambda l: (snapped_texts[l.snapped], -l.answer)).snapped
            top = Counter(l.entry for l in named).most_common(1)[0][0]
            slot.name = top or lead_key(clean_pred_line(slot.text).split())
        runner = scored[1][0] if len(scored) > 1 else (scored[0][0] + 1 if scored else 1.0)
        leads = Counter(l.lead for l in named)
        slot.features = {
            "support": len(named) / max(n_answers, 1), "support_n": len(named),
            "in_greedy": float(any(l.answer == 0 for l in named)),
            "snapped": float(bool(scored) and scored[0][1] <= threshold),
            "dist": mean, "margin": (runner - scored[0][0]) if scored else 0.0,
            "log_freq": math.log1p(self.s.freq.get(slot.name, 0)), "strength_match": match,
            "raw_agreement": leads.most_common(1)[0][1] / len(named),
            "mean_position": sum(l.position for l in named) / len(named),
            "name_len": len(name_key(slot.name)),
            "entry_agreement": Counter(l.entry for l in named).most_common(1)[0][1] / len(named),
        }

    def build(self, answers: list[list[str] | None], params, cluster: float) -> list[Slot]:
        alpha, beta, threshold, _ = params
        slots: list[Slot] = []
        n_answers = sum(a is not None for a in answers)
        for index, answer in enumerate(answers):
            if answer is None:
                continue
            for line in self.lines(answer, index, params):
                best, best_cost = None, math.inf
                for slot in slots:
                    if any(l.answer == index for l in slot.lines):
                        continue
                    if line.entry and any(l.entry == line.entry for l in slot.lines):
                        cost = 0.0
                    else:
                        cost = min(safe_cer(l.lead, line.lead) for l in slot.lines) if line.lead else math.inf
                    if cost < best_cost:
                        best, best_cost = slot, cost
                if best is not None and best_cost <= cluster:
                    best.lines.append(line)
                else:
                    slots.append(Slot(lines=[line]))
        for slot in slots:
            self.finish(slot, params, n_answers)
        for slot in slots:
            slot.features["page_slots"] = len(slots)
        return slots


def finalize(slots: list[Slot], keep: list[bool]) -> list[str]:
    """Kept slots in reading order; a slot whose name repeats (or is contained in) a stronger kept slot's name is dropped."""
    chosen = sorted((s for s, k in zip(slots, keep) if k), key=lambda s: -s.features["support"])
    out, names = [], []
    for slot in chosen:
        key = name_key(slot.text.split()[0] if not slot.name else slot.name) or name_key(slot.text)
        if any(key == n or (len(key) >= 4 and key in n) for n in names):
            continue
        names.append(key); out.append(slot)
    out.sort(key=lambda s: s.features["mean_position"])
    return [s.text for s in out]


def page_score(golds, lines) -> tuple[int, int, int]:
    pairs, _, _ = _match(golds, lines)
    return sum(kind == "EXACT" for _, _, kind in pairs), len(lines), len(golds)


def slot_label(slot: Slot, golds) -> int:
    return int(any(name_key(g.medication_name) == name_key(evaluator.best_pred_view(slot.text, g.medication_name)) for g in golds))


def robust(text: str) -> list[str] | None:
    """fair_compare.robust_parse (recovers lines from looped / truncated JSON); None when nothing parses."""
    from fair_compare import robust_parse
    lines, how = robust_parse(text)
    return None if how == "failed" else lines


PARSE = [parse]  # --robust-parse swaps in robust()


def load_pages(path: Path, annotations: dict) -> list[tuple[dict, list, list]]:
    parse = PARSE[0]
    pages = []
    for line in path.read_text().split("\n"):  # not splitlines(): model text can hold U+2028/U+0085 inside strings
        if line.strip():
            row = json.loads(line)
            pages.append((row, [parse(t) for t in [row["greedy"]] + row["samples"]],
                          _golds(annotations[row["key"]].get("medications") or [])))
    return pages


def setup(lexicon: Path = ROOT / "data/drug_lexicon_v2_train.txt"):
    evaluator.NAME_MATCH = "canonical"
    searcher = Searcher(lexicon, ROOT / "data/external/eg-drugs/eg_drugs.csv",
                        ROOT / "normalized_gold_v1/merged_normalized_gold_annotations.json",
                        ROOT / "normalized_gold_v1/real_train_dev_test_split_v2.json")
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        (ROOT / "normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    return SlotVoter(searcher), annotations


def write_slots(voter, pages, params, cluster, path: Path) -> None:
    with path.open("w", encoding="utf-8", errors="replace") as handle:  # lone surrogates in raw model output -> "?"
        for row, answers, golds in pages:
            slots = voter.build(answers, params, cluster)
            handle.write(json.dumps({
                "key": row["key"], "image_filename": row["image_filename"], "gold_medications": row["gold_medications"],
                "raw_answers": answers,
                "slots": [{"text": s.text, "name": s.name, "features": s.features, "candidates": s.candidates,
                           "raw_lines": [l.text for l in s.lines], "label": slot_label(s, golds)} for s in slots],
            }, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-samples", type=Path, default=Path("outputs/voting/qwen3vl_8b_grpo/dev_n8.jsonl"))
    parser.add_argument("--test-samples", type=Path, default=Path("outputs/voting/qwen3vl_8b_grpo/test_n8.jsonl"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs/slot_vote/8b_rl"))
    parser.add_argument("--lexicon", type=Path, default=ROOT / "data/drug_lexicon_v2_train.txt")
    parser.add_argument("--robust-parse", action="store_true", help="Recover lines from looped/truncated answers")
    parser.add_argument("--fixed", help="Skip the sweep: 'alpha,beta,threshold,cluster,pool' (pool 0/1)")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.robust_parse:
        PARSE[0] = robust
    voter, annotations = setup(args.lexicon)
    dev = load_pages(args.dev_samples, annotations)
    if args.fixed:
        alpha, beta, threshold, cluster, pool = (float(x) for x in args.fixed.split(","))
        voter.pool = bool(pool)
        write_slots(voter, dev, (alpha, beta, threshold, 0.0), cluster, args.outdir / "dev_slots.jsonl")
        write_slots(voter, load_pages(args.test_samples, annotations), (alpha, beta, threshold, 0.0), cluster,
                    args.outdir / "test_slots.jsonl")
        return 0
    grid = {}
    for pool, threshold, cluster in itertools.product([False, True], [0.5, 0.6], [0.0, 0.15, 0.3]):
        voter.pool = pool
        params = (0.1, 0.2, threshold, 0.0)  # alpha, beta from the search v2 + voting dev choice
        built = [(voter.build(answers, params, cluster), golds) for _, answers, golds in dev]
        for k in (3, 4, 5, 6):
            tp = p = g = 0
            for slots, golds in built:
                a, b, c = page_score(golds, finalize(slots, [s.features["support_n"] >= k for s in slots]))
                tp += a; p += b; g += c
            name = f"pool{int(pool)}_t{threshold}_c{cluster}_k{k}"
            grid[name] = {"params": [0.1, 0.2, threshold, cluster], "pool": pool, "k": k, "f1": 2 * tp / (p + g),
                          "precision": tp / max(p, 1), "recall": tp / g}
            print(name, {x: round(v, 4) for x, v in grid[name].items() if x in ("f1", "precision", "recall")}, flush=True)
    best = max(grid.values(), key=lambda v: v["f1"])
    (args.outdir / "grid_dev.json").write_text(json.dumps({"best": best, "grid": grid}, indent=1))
    alpha, beta, threshold, cluster = best["params"]
    params = (alpha, beta, threshold, 0.0)
    voter.pool = best["pool"]
    write_slots(voter, dev, params, cluster, args.outdir / "dev_slots.jsonl")
    write_slots(voter, load_pages(args.test_samples, annotations), params, cluster, args.outdir / "test_slots.jsonl")
    print("best", json.dumps(best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
