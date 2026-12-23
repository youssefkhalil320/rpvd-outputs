#!/usr/bin/env python3
"""Risk-controlled prescription reading (selective prediction with a calibrated guarantee + candidate sets).

Input: slots with trained-verifier features (slot_vote / verify_slots merge) for dev and test, and the raw
verifier option probabilities. The keep/drop classifier (slot_decide) gives every output line a confidence p:
out-of-fold on dev (5-fold by page), refit on all of dev for test.

1. Auto-accept guarantee (Learn-then-Test, fixed-sequence over a descending grid of lambda): accept an output
   line only if p >= lambda. On dev, lambda is the smallest grid value such that every larger value (and itself)
   has a Clopper-Pearson upper confidence bound (level 1 - delta) on the error rate of accepted lines <= alpha.
   Error = the accepted line does not name a gold drug of its page exactly (canonical matching); the
   wrong-real-drug rate is reported too. The guarantee assumes exchangeable lines; lines on one page are
   correlated, so test realisations are reported alongside.
2. Candidate sets for deferred lines (split conformal over dev slots whose gold drug is among the verifier
   options): set = options with verifier probability >= 1 - q, q the conformal quantile of 1 - p(true option)
   at level 1 - beta. Reported on test: coverage, coverage over all deferred gold lines (including ones whose
   drug is in no option), mean set size.
Writes risk_control.json with dev calibration, test results and the full risk-coverage curves.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import name_key
from rl_reward import _golds, _match
from slot_decide import BASE, VERIFIER, Slot, choose, features, finalize, fit, predict
from rapidfuzz.distance import Levenshtein

from evaluate_real_fields_from_fulltext import best_pred_view
from verify_slots import build_options

LENIENT = False  # typo-tolerant correctness: also correct when the aligned gold name is unlisted and the line names
                 # a listed drug within 2 edits of it (likely annotator typo); gold itself is never changed

WIDTH = len(BASE) + 3 + len(VERIFIER)


def lines_with_conf(page, probs, tau, switch):
    """Final output lines of a page (as slot_decide.page_lines) with the confidence and slot index of each."""
    slots, conf = [], {}
    for i, (s, p) in enumerate(zip(page["slots"], probs)):
        text, name = s["text"], s["name"]
        v = s.get("verifier")
        if switch is not None and v and v["choice"] not in (None, "NONE") and v["p_choice"] >= switch:
            rest = s["text"][len(s["name"]):].strip() if s["text"].startswith(s["name"]) else " ".join(s["text"].split()[1:])
            text, name = (v["choice"] + " " + rest).strip(), v["choice"]
        slot = Slot(name=name, text=text, features=s["features"])
        slots.append((slot, p >= tau)); conf[id(slot)] = (float(p), i)
    kept = finalize([s for s, _ in slots], [k for _, k in slots])
    by_text = {s.text: conf[id(s)] for s, _ in slots}
    return [(t, *by_text[t]) for t in kept]


def clopper_pearson_upper(errors: int, n: int, delta: float) -> float:
    return 1.0 if n == 0 else (1.0 if errors == n else float(beta_dist.ppf(1 - delta, errors + 1, n - errors)))


def line_records(pages, probs_list, taus, switches, annotations, real_keys):
    out = []
    for page, probs, tau, switch in zip(pages, probs_list, taus, switches):
        golds = _golds(annotations[page["key"]].get("medications") or [])
        lines = lines_with_conf(page, probs, tau, switch)
        pairs, _, _ = _match(golds, [t for t, _, _ in lines])
        exact = {p.index for g, p, kind in pairs if kind == "EXACT"}
        if LENIENT:
            for g, p, kind in pairs:
                gk, pk = name_key(g.medication_name), name_key(best_pred_view(p.line, g.medication_name))
                if kind != "EXACT" and gk not in real_keys and pk in real_keys and Levenshtein.distance(gk, pk) <= 2:
                    exact.add(p.index)
        for j, (text, p, slot) in enumerate(lines):
            words = text.split()
            real = any(name_key(" ".join(words[:k])) in real_keys for k in (1, 2, 3))
            out.append({"key": page["key"], "slot": slot, "text": text, "p": p, "correct": j in exact,
                        "wrong_real": (j not in exact) and real, "n_gold": len(golds)})
    return out


def curve(records, n_gold_total, grid):
    rows = []
    for lam in grid:
        acc = [r for r in records if r["p"] >= lam]
        err = sum(not r["correct"] for r in acc)
        rows.append({"lambda": round(float(lam), 4), "accepted_lines": len(acc), "accepted_frac": len(acc) / max(len(records), 1),
                     "error_rate": err / max(len(acc), 1), "wrong_real_rate": sum(r["wrong_real"] for r in acc) / max(len(acc), 1),
                     "auto_recall": sum(r["correct"] for r in acc) / n_gold_total, "errors": err})
    return rows


def true_option(page, slot_index, options, golds):
    pairs, _, _ = _match(golds, [s["text"] for s in page["slots"]])
    gold = next((g for g, p, _ in pairs if p.index == slot_index), None)
    if gold is None:
        return None, False
    gk = name_key(gold.medication_name)
    hits = [j for j, o in enumerate(options[:-1]) if name_key(o) == gk]
    return (hits[0] if hits else None), True


def build_lines(dev_slots: Path, test_slots: Path):
    """Keep/drop confidences of every output line: out-of-fold on dev (5-fold by page), refit on all dev for test.
    Returns dev pages, test pages, dev lines, test lines, annotations, tau and switch used on test."""
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    real_keys = {name_key(l.strip()) for l in open("data/drug_lexicon_v2_external.txt") if l.strip()}
    load = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    dev, test = load(dev_slots), load(test_slots)
    split = json.loads(Path("normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
    assert all(p["key"] in set(split["dev"]) for p in dev) and all(p["key"] in set(split["test"]) for p in test)
    X = [np.array([features(s, True) for s in p["slots"]]).reshape(-1, WIDTH) for p in dev]
    y = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in dev]
    folds = np.arange(len(dev)) % 5
    np.random.default_rng(0).shuffle(folds)
    oof, taus, switches = [None] * len(dev), [None] * len(dev), [None] * len(dev)
    for f in range(5):
        tr = [i for i in range(len(dev)) if folds[i] != f]
        model = fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        tau, switch, _ = choose([dev[i] for i in tr], [predict(model, X[i]) for i in tr], annotations, True)
        for i in range(len(dev)):
            if folds[i] == f:
                oof[i], taus[i], switches[i] = predict(model, X[i]), tau, switch
    model = fit(np.vstack(X), np.concatenate(y))
    tau, switch, _ = choose(dev, [predict(model, x) for x in X], annotations, True)
    test_probs = [predict(model, np.array([features(s, True) for s in p["slots"]]).reshape(-1, WIDTH)) for p in test]
    dev_lines = line_records(dev, oof, taus, switches, annotations, real_keys)
    test_lines = line_records(test, test_probs, [tau] * len(test), [switch] * len(test), annotations, real_keys)
    return dev, test, dev_lines, test_lines, annotations, tau, switch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--dev-verifier", required=True, help="glob of raw verifier outputs on dev slots")
    parser.add_argument("--test-verifier", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.15])
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--set-beta", type=float, default=0.10)
    parser.add_argument("--lenient", action="store_true", help="Typo-tolerant correctness (see LENIENT)")
    args = parser.parse_args()
    global LENIENT
    LENIENT = args.lenient
    args.outdir.mkdir(parents=True, exist_ok=True)
    dev, test, dev_lines, test_lines, annotations, tau, switch = build_lines(args.dev_slots, args.test_slots)
    gold_n = lambda pages: sum(len(_golds(annotations[p["key"]].get("medications") or [])) for p in pages)
    dev_gold, test_gold = gold_n(dev), gold_n(test)
    # Pre-specified grid: dev OOF confidence quantiles accepting the top 5%, 10%, ..., 100% of lines (descending),
    # so the most conservative hypothesis still has enough lines to be testable (fixed-sequence LTT stays valid).
    dev_p = np.array([r["p"] for r in dev_lines])
    grid = [float(np.quantile(dev_p, 1 - f)) for f in np.arange(0.05, 1.0001, 0.05)]
    result = {"grid_accept_fracs": [round(f, 2) for f in np.arange(0.05, 1.0001, 0.05)], "tau_test": tau, "switch_test": switch, "dev_gold": dev_gold, "test_gold": test_gold,
              "all_lines": {"dev": curve(dev_lines, dev_gold, [0.0])[0], "test": curve(test_lines, test_gold, [0.0])[0]},
              "guarantee": {}, "curves": {"dev": curve(dev_lines, dev_gold, grid), "test": curve(test_lines, test_gold, grid)}}
    for alpha in args.alphas:
        chosen = None
        for lam in grid:  # fixed-sequence testing from the most conservative threshold down
            acc = [r for r in dev_lines if r["p"] >= lam]
            if not acc:
                continue
            ucb = clopper_pearson_upper(sum(not r["correct"] for r in acc), len(acc), args.delta)
            if ucb > alpha:
                break
            chosen = (float(lam), ucb)
        if chosen is None:
            result["guarantee"][str(alpha)] = {"lambda": None}
            continue
        lam, ucb = chosen
        result["guarantee"][str(alpha)] = {"lambda": lam, "dev_ucb": round(ucb, 4),
                                           "dev": curve(dev_lines, dev_gold, [lam])[0], "test": curve(test_lines, test_gold, [lam])[0]}
    # candidate sets for deferred lines (deferral threshold = the alpha=0.10 lambda when available)
    lam_defer = (result["guarantee"].get("0.1") or {}).get("lambda") or 1.0
    verif = {}
    for name, pattern in (("dev", args.dev_verifier), ("test", args.test_verifier)):
        verif[name] = {(r["key"], r["slot"]): r for f in sorted(glob.glob(pattern)) for r in map(json.loads, open(f))}

    def set_items(pages, lines, name):
        deferred = {(r["key"], r["slot"]) for r in lines if r["p"] < lam_defer}
        items = []
        for page in pages:
            golds = _golds(annotations[page["key"]].get("medications") or [])
            for i in range(len(page["slots"])):
                if (page["key"], i) not in deferred:
                    continue
                v = verif[name][(page["key"], i)]
                t, aligned = true_option(page, i, v["options"], golds)
                if aligned:
                    items.append((v["probs"], t))
        return items

    dev_items, test_items = set_items(dev, dev_lines, "dev"), set_items(test, test_lines, "test")
    scores = sorted(1 - probs[t] for probs, t in dev_items if t is not None)
    n = len(scores)
    q = scores[min(n - 1, math.ceil((n + 1) * (1 - args.set_beta)) - 1)] if n else 1.0
    def evaluate_sets(items):
        sizes = [sum(p >= 1 - q for p in probs[:-1]) for probs, _ in items]
        hit = [t is not None and probs[t] >= 1 - q for probs, t in items]
        solvable = [t is not None for _, t in items]
        return {"deferred_gold_lines": len(items), "true_in_options": sum(solvable),
                "coverage_given_in_options": sum(hit) / max(sum(solvable), 1),
                "coverage_all_deferred": sum(hit) / max(len(items), 1),
                "mean_set_size": float(np.mean(sizes)) if sizes else 0.0,
                "empty_set_frac": float(np.mean([z == 0 for z in sizes])) if sizes else 0.0,
                "mean_size_nonempty": float(np.mean([z for z in sizes if z])) if any(sizes) else 0.0,
                "median_set_size": float(np.median(sizes)) if sizes else 0.0}
    result["candidate_sets"] = {"beta": args.set_beta, "q": q, "defer_lambda": lam_defer,
                                "dev": evaluate_sets(dev_items), "test": evaluate_sets(test_items)}
    (args.outdir / "risk_control.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
