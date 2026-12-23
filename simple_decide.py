#!/usr/bin/env python3
"""One-threshold decision rules for slots, as ablations of the keep/drop classifier (slot_decide.py).

  vote:     keep a slot when its reading agreement (features.support) >= tau; name = majority name.
  verifier: name = the trained verifier's choice; keep when that choice is not NONE and p_choice >= tau.

tau is the only parameter. Dev numbers are 5-fold cross-validated by page (tau chosen on the other folds,
same folds as slot_decide.py); tau refit on all of dev is applied once to test, scored with the evaluator and
compared with --baseline by paired bootstrap.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as evaluator
from slot_decide import f1, page_lines


def scores(page: dict, rule: str) -> np.ndarray:
    if rule == "vote":
        return np.array([s["features"]["support"] for s in page["slots"]])
    return np.array([0.0 if s["verifier"]["choice"] in (None, "NONE") else s["verifier"]["p_choice"] for s in page["slots"]])


def choose(pages, probs, annotations, switch) -> float:
    grid = np.unique(np.round(np.quantile(np.concatenate(probs), np.linspace(0.05, 0.95, 61)), 4))
    return float(max(grid, key=lambda t: f1(pages, probs, t, switch, annotations)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rule", choices=("vote", "verifier"), required=True)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="per_medication.csv of the full system")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    load = lambda p: [json.loads(l) for l in p.read_text().split("\n") if l.strip()]
    switch = 0.0 if args.rule == "verifier" else None  # verifier rule always takes the verifier's name
    dev = load(args.dev_slots)
    probs = [scores(p, args.rule) for p in dev]
    folds = np.arange(len(dev)) % 5
    np.random.default_rng(0).shuffle(folds)
    tp = pr = g = 0
    from rl_reward import _golds
    from slot_vote import page_score
    taus = []
    for f in range(5):
        tr = [i for i in range(len(dev)) if folds[i] != f]
        tau = choose([dev[i] for i in tr], [probs[i] for i in tr], annotations, switch)
        taus.append(tau)
        for i in range(len(dev)):
            if folds[i] == f:
                a, b, c = page_score(_golds(annotations[dev[i]["key"]].get("medications") or []),
                                     page_lines(dev[i], probs[i], tau, switch))
                tp += a; pr += b; g += c
    tau = choose(dev, probs, annotations, switch)
    result = {"rule": args.rule, "dev_cv": {"f1": 2 * tp / (pr + g), "precision": tp / pr, "recall": tp / g, "fold_taus": taus},
              "tau": tau}
    path = args.outdir / "test_pred.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for page in load(args.test_slots):
            handle.write(json.dumps({"key": page["key"], "image_filename": page["image_filename"],
                                     "gold_medications": page["gold_medications"],
                                     "full_text": page_lines(page, scores(page, args.rule), tau, switch), "error": ""},
                                    ensure_ascii=False) + "\n")
    common = ["--gold-from-annotations", "--name-match", "canonical", "--safety-lexicon", "data/drug_lexicon_v2_external.txt",
              "--synth-data-dir", "data/SynthPresMerged", "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json",
              "--split", "test", "--bootstrap", "1000"]
    for name, extra in (("test_eval", []),):
        subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path), "--outdir",
                        str(args.outdir / name)] + extra + common, check=True, stdout=subprocess.DEVNULL)
        o = json.loads((args.outdir / name / "results.json").read_text())["overall"]
        result[name] = {"f1": o["name_f1"], "precision": o["name_precision"], "recall": o["name_recall"],
                        "wrong_real_drug_per_line": o["safety"]["wrong_real_drug_per_predicted_line"]}
    paired = subprocess.run([sys.executable, "compare_models_bootstrap.py", "--a", str(args.baseline),
                             "--b", str(args.outdir / "test_eval/per_medication.csv")], capture_output=True, text=True)
    result["test_paired_vs_baseline"] = paired.stdout[-1500:]
    (args.outdir / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
