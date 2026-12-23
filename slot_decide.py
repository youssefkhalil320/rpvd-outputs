#!/usr/bin/env python3
"""Keep/drop classifier for slots (slot_vote.py), optionally with VLM verifier outputs (verify_slots.py).

Each slot's label is 1 when its line names a gold drug exactly (canonical matching). A logistic regression
on slot features predicts that; slots with p >= tau are kept, then duplicates are removed (slot_vote.finalize).
With verifier probabilities, the slot's name can also be replaced by the verifier's choice when its
probability is >= --switch (both tau and switch are chosen on dev).

Dev numbers are 5-fold cross-validated by page (fit, tau and switch chosen on the other folds only).
The model refit on all of dev is then applied once to test and scored with the evaluator, with a
paired bootstrap against --baseline (per_medication.csv of the current best system).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import name_key
from rl_reward import _golds
from slot_vote import Slot, finalize, page_score

BASE = ["support", "in_greedy", "snapped", "dist", "margin", "log_freq", "strength_match", "raw_agreement",
        "entry_agreement", "name_len", "page_slots"]
VERIFIER = ["v_top", "v_none", "v_chosen", "v_raw"]


EXTRA: list[str] = []  # optional extra slot features (--extra-features), 0 when absent


def features(slot: dict, use_verifier: bool) -> list[float]:
    f = slot["features"]
    x = [f[k] for k in BASE] + [float(f.get(k, 0.0)) for k in EXTRA] + [f["support"] ** 2, f["support"] * f["dist"], f["mean_position"] / max(f["page_slots"], 1)]
    if use_verifier:
        x += [slot["verifier"][k] for k in VERIFIER]
    return x


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 3000) -> tuple:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):  # full-batch gradient descent; the problem is small and convex
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        w -= 0.1 * (Z.T @ (p - y) / len(y) + l2 * w / len(y))
        b -= 0.1 * float(np.mean(p - y))
    return mu, sd, w, b


def predict(model, X: np.ndarray) -> np.ndarray:
    mu, sd, w, b = model
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def page_lines(page: dict, probs, tau: float, switch: float | None) -> list[str]:
    slots = []
    for s, p in zip(page["slots"], probs):
        text, name = s["text"], s["name"]
        v = s.get("verifier")
        if switch is not None and v and v["choice"] not in (None, "NONE") and v["p_choice"] >= switch:
            rest = s["text"][len(s["name"]):].strip() if s["text"].startswith(s["name"]) else " ".join(s["text"].split()[1:])
            text, name = (v["choice"] + " " + rest).strip(), v["choice"]
        slots.append((Slot(name=name, text=text, features=s["features"]), p >= tau))
    return finalize([s for s, _ in slots], [k for _, k in slots])


def f1(pages, probs_per_page, tau, switch, annotations) -> float:
    tp = p = g = 0
    for page, probs in zip(pages, probs_per_page):
        a, b, c = page_score(_golds(annotations[page["key"]].get("medications") or []), page_lines(page, probs, tau, switch))
        tp += a; p += b; g += c
    return 2 * tp / (p + g)


def choose(pages, probs, annotations, use_switch: bool) -> tuple[float, float | None, float]:
    best = (-1.0, 0.5, None)
    for tau in np.arange(0.15, 0.75, 0.025):
        for switch in ([None] + [0.5, 0.6, 0.7, 0.8, 0.9] if use_switch else [None]):
            score = f1(pages, probs, tau, switch, annotations)
            if score > best[0]:
                best = (score, float(tau), switch)
    return best[1], best[2], best[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--verifier", action="store_true", help="Use slot['verifier'] features and name switching")
    parser.add_argument("--baseline", type=Path, default=Path("outputs/search_vote/8b_rl/test_best_eval/per_medication.csv"))
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--extra-features", default="", help="comma-separated extra slot feature names")
    args = parser.parse_args()
    EXTRA[:] = [k for k in args.extra_features.split(",") if k]
    args.outdir.mkdir(parents=True, exist_ok=True)
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    load = lambda p: [json.loads(l) for l in p.read_text().split("\n") if l.strip()]
    dev = load(args.dev_slots)
    width = len(BASE) + len(EXTRA) + 3 + 4 * args.verifier
    X = [np.array([features(s, args.verifier) for s in page["slots"]]).reshape(-1, width) for page in dev]
    y = [np.array([s["label"] for s in page["slots"]], dtype=float) for page in dev]
    folds = np.arange(len(dev)) % 5
    np.random.default_rng(0).shuffle(folds)
    oof = [None] * len(dev)
    choices = []
    for f in range(5):
        tr = [i for i in range(len(dev)) if folds[i] != f]
        model = fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        tau, switch, _ = choose([dev[i] for i in tr], [predict(model, X[i]) for i in tr], annotations, args.verifier)
        choices.append((tau, switch))
        for i in range(len(dev)):
            if folds[i] == f:
                oof[i] = (predict(model, X[i]), tau, switch)
    tp = p = g = 0
    for page, (probs, tau, switch) in zip(dev, oof):
        a, b, c = page_score(_golds(annotations[page["key"]].get("medications") or []), page_lines(page, probs, tau, switch))
        tp += a; p += b; g += c
    cv = {"f1": 2 * tp / (p + g), "precision": tp / p, "recall": tp / g, "fold_choices": choices}
    # Out-of-fold dev predictions (for paired dev gates and risk-coverage): page lines + per-slot keep probabilities.
    with (args.outdir / "dev_oof_pred.jsonl").open("w", encoding="utf-8") as handle:
        for page, (probs, tau, switch) in zip(dev, oof):
            handle.write(json.dumps({"key": page["key"], "image_filename": page["image_filename"],
                                     "gold_medications": page["gold_medications"], "full_text": page_lines(page, probs, tau, switch),
                                     "error": "", "slot_probs": [round(float(q), 5) for q in probs], "tau": tau, "switch": switch},
                                    ensure_ascii=False) + "\n")
    model = fit(np.vstack(X), np.concatenate(y))
    tau, switch, dev_fit = choose(dev, [predict(model, x) for x in X], annotations, args.verifier)
    result = {"dev_cv": cv, "dev_refit_in_sample_f1": dev_fit, "tau": tau, "switch": switch,
              "weights": dict(zip(BASE + EXTRA + ["support2", "support_x_dist", "rel_position"] + (VERIFIER if args.verifier else []),
                                  np.round(model[2], 3).tolist()))}
    print(json.dumps(result, indent=1), flush=True)
    if not args.no_test:
        test = load(args.test_slots)
        path = args.outdir / "test_pred.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for page in test:
                probs = predict(model, np.array([features(s, args.verifier) for s in page["slots"]]).reshape(-1, X[0].shape[1]))
                handle.write(json.dumps({"key": page["key"], "image_filename": page["image_filename"],
                                         "gold_medications": page["gold_medications"],
                                         "full_text": page_lines(page, probs, tau, switch), "error": ""}, ensure_ascii=False) + "\n")
        subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path), "--outdir", str(args.outdir / "test_eval"),
                        "--gold-from-annotations", "--name-match", "canonical", "--safety-lexicon", "data/drug_lexicon_v2_external.txt",
                        "--synth-data-dir", "data/SynthPresMerged", "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json",
                        "--split", "test", "--bootstrap", "1000"], check=True, stdout=subprocess.DEVNULL)
        o = json.loads((args.outdir / "test_eval/results.json").read_text())["overall"]
        result["test"] = {"f1": o["name_f1"], "precision": o["name_precision"], "recall": o["name_recall"],
                          "wrong_real_drug_per_line": o["safety"]["wrong_real_drug_per_predicted_line"]}
        paired = subprocess.run([sys.executable, "compare_models_bootstrap.py", "--a", str(args.baseline),
                                 "--b", str(args.outdir / "test_eval/per_medication.csv")], capture_output=True, text=True)
        result["test_paired_vs_baseline"] = paired.stdout[-1500:]
        print(json.dumps(result["test"], indent=1)); print(paired.stdout[-1500:])
    (args.outdir / "result.json").write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
