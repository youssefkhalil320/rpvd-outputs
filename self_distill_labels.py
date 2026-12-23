#!/usr/bin/env python3
"""Self-distillation round 2: pseudo-labels from the full pipeline (9 answers -> slots -> trained verifier ->
keep/drop classifier), with a per-line confidence filter instead of raw vote support.

  slots      build slots (list v3, dev-chosen settings) for unlabeled answer files, in parallel
  calibrate  on dev (labels known): out-of-fold classifier probabilities; for each filter, pages kept, line
             precision (exact), gold recall on kept pages, complete pages, lines per page
  label      fit the classifier on all dev slots, apply it to unlabeled slots, keep pages that pass the
             chosen filter; writes JSONL {key, image, full_text, p} for train_qwen3vl_2b_fulltext --extra-train-jsonl

A page passes filter (hi, lo) when every slot is confidently kept (p >= hi) or confidently dropped (p <= lo),
at least one line is kept, and (complete=True) the kept lines are not fewer than the median answer length.
Pages whose label overlaps a dev/test gold page (name Jaccard >= 0.6, >= 2 drugs) are dropped.
"""

from __future__ import annotations

import argparse
import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FILTERS = {"hi0.8_lo0.1": (0.8, 0.1, True), "hi0.7_lo0.15": (0.7, 0.15, True), "hi0.6_lo0.2": (0.6, 0.2, True),
           "hi0.7_lo0.15_nocomplete": (0.7, 0.15, False)}


def _build(args):
    paths, out, images = args
    from slot_vote import SlotVoter, setup
    from search_vote import parse
    voter, _ = setup(Path("data/drug_lexicon_v3_train.txt"))
    voter.pool = False
    with open(out, "w", encoding="utf-8") as handle:
        for path in paths:
            for line in open(path):
                row = json.loads(line)
                answers = [parse(t) for t in [row["greedy"]] + row["samples"]]
                slots = voter.build(answers, (0.1, 0.2, 0.5, 0.0), 0.0)
                sizes = sorted(len(a) for a in answers if a)
                handle.write(json.dumps({
                    "key": row["key"], "image_filename": row["image_filename"], "image": images.get(row["key"]),
                    "gold_medications": [], "median_answer_lines": sizes[len(sizes) // 2] if sizes else 0,
                    "slots": [{"text": s.text, "name": s.name, "features": s.features, "candidates": s.candidates,
                               "raw_lines": [l.text for l in s.lines], "label": 0} for s in slots]}, ensure_ascii=False) + "\n")
    return out


def page_decision(page, probs, tau, switch, hi, lo, complete):
    from slot_decide import page_lines
    if any(lo < p < hi for p in probs):
        return None
    lines = page_lines(page, probs, tau, switch)
    if not lines or (complete and len(lines) < page.get("median_answer_lines", 0)):
        return None
    return lines


def classifier(dev):
    from slot_decide import BASE, VERIFIER, choose, features, fit, predict
    import evaluate_real_fields_from_fulltext as evaluator
    evaluator.NAME_MATCH = "canonical"
    width = len(BASE) + 3 + len(VERIFIER)
    X = [np.array([features(s, True) for s in p["slots"]]).reshape(-1, width) for p in dev]
    y = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in dev]
    return X, y, width


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slots"); s.add_argument("--answers", required=True); s.add_argument("--outdir", type=Path, required=True)
    s.add_argument("--images-json", type=Path, default=Path("normalized_gold_v1/unlabeled_pool_all_v2.json"))
    s.add_argument("--workers", type=int, default=24)
    c = sub.add_parser("calibrate"); c.add_argument("--dev-slots", type=Path, required=True); c.add_argument("--output", type=Path, required=True)
    l = sub.add_parser("label"); l.add_argument("--dev-slots", type=Path, required=True)
    l.add_argument("--slots", nargs="+", required=True); l.add_argument("--filter", default="hi0.7_lo0.15")
    l.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.cmd == "slots":
        images = {Path(p).stem: p for p in json.loads(args.images_json.read_text())}
        files = sorted(glob.glob(args.answers))
        args.outdir.mkdir(parents=True, exist_ok=True)
        jobs = [([f], str(args.outdir / f"slots_{Path(f).stem}.jsonl"), images) for f in files]
        with ProcessPoolExecutor(args.workers) as ex:
            for out in ex.map(_build, jobs):
                print("wrote", out, flush=True)
        return 0

    from slot_decide import choose, fit, page_lines, page_score, predict
    from rl_reward import _golds
    load = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    dev = load(args.dev_slots)
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    X, y, width = classifier(dev)

    if args.cmd == "calibrate":
        folds = np.arange(len(dev)) % 5
        np.random.default_rng(0).shuffle(folds)
        oof = [None] * len(dev)
        for f in range(5):
            tr = [i for i in range(len(dev)) if folds[i] != f]
            model = fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
            tau, switch, _ = choose([dev[i] for i in tr], [predict(model, X[i]) for i in tr], annotations, True)
            for i in range(len(dev)):
                if folds[i] == f:
                    oof[i] = (predict(model, X[i]), tau, switch)
        # dev pages carry no median_answer_lines; use the number of slots with support >= half of the answers
        result = {}
        for name, (hi, lo, complete) in FILTERS.items():
            pages = lines = exact = gold = full = 0
            for page, (probs, tau, switch) in zip(dev, oof):
                page = dict(page)
                page["median_answer_lines"] = sum(s["features"]["support"] >= 0.5 for s in page["slots"])
                out = page_decision(page, probs, tau, switch, hi, lo, complete)
                if out is None:
                    continue
                golds = _golds(annotations[page["key"]].get("medications") or [])
                a, b, g = page_score(golds, out)
                pages += 1; lines += b; exact += a; gold += g; full += int(a == g == b)
            result[name] = {"pages_kept_frac": round(pages / len(dev), 3), "lines_per_page": round(lines / max(pages, 1), 2),
                            "line_precision_exact": round(exact / max(lines, 1), 3),
                            "gold_recall_on_kept_pages": round(exact / max(gold, 1), 3),
                            "complete_pages_frac": round(full / max(pages, 1), 3)}
            print(name, result[name], flush=True)
        args.output.write_text(json.dumps(result, indent=1))
        return 0

    hi, lo, complete = FILTERS[args.filter]
    model = fit(np.vstack(X), np.concatenate(y))
    tau, switch, _ = choose(dev, [predict(model, x) for x in X], annotations, True)
    split = json.loads(Path("normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
    from evaluate_real_fields_from_fulltext import name_key
    held = set(split["dev"]) | set(split["test"]) | set(split["excluded"])
    held_names = [n for k, a in annotations.items() if k in held
                  for n in [{name_key(m.get("medication_name") or "") for m in a.get("medications") or []} - {""}] if len(n) >= 2]
    from slot_decide import features
    kept = total = overlap = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for path in args.slots:
            for page in load(path):
                total += 1
                if not page["slots"]:
                    continue
                probs = predict(model, np.array([features(s, True) for s in page["slots"]]).reshape(-1, width))
                lines = page_decision(page, probs, tau, switch, hi, lo, complete)
                if lines is None:
                    continue
                names = {name_key(t) for t in lines} - {""}
                if len(names) >= 2 and any(len(names & h) / len(names | h) >= 0.6 for h in held_names):
                    overlap += 1; continue
                kept += 1
                handle.write(json.dumps({"key": f"pseudo2_{page['key']}", "image": page["image"], "full_text": lines},
                                        ensure_ascii=False) + "\n")
    print(f"filter {args.filter}: kept {kept}/{total} pages (tau {tau:.3f}, switch {switch}); dropped {overlap} overlapping dev/test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
