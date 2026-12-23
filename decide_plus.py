#!/usr/bin/env python3
"""Decision-stage variants on top of slot_decide (same slots, verifier features, folds and evaluator).

Modes (each dev-cross-validated exactly like slot_decide: 5 folds by page, every setting chosen on the other folds):
  base        slot_decide: keep a slot when its keep-probability >= tau (verifier rename at >= switch)
  ef1         expected-F1 set selection per page instead of one global tau: slots sorted by keep-probability, the
              top-j set maximising 2 * sum(p in set) / (j + sum(p over page) + c) is output (exact under independence;
              c = expected gold drugs no slot covers, tuned on dev)
  router      per slot, a second logistic model predicts whether the slot's most common RAW reading is right; the
              raw reading replaces the list-matched text when p_raw > p_keep + delta (keeps out-of-list products
              as written instead of snapping them to a different, real drug)
  router_ef1  both
Extra slot features (e.g. the reader-likelihood ones from score_candidates.py) go in with --extra-features.
Every mode is scored on test once; the dev-best mode is marked. Writes <outdir>/<mode>/{test_pred.jsonl,test_eval}
and <outdir>/result.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as evaluator
import slot_decide
from rl_reward import _golds
from slot_decide import BASE, EXTRA, VERIFIER, features, fit, predict
from slot_vote import Slot, finalize, page_score, slot_label

TAUS = np.arange(0.15, 0.75, 0.025)
SWITCHES = [None, 0.5, 0.6, 0.7, 0.8, 0.9]
DELTAS = [0.0, 0.1, 0.2, 0.3]
CS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]


def raw_rep(slot: dict) -> str:
    return Counter(slot["raw_lines"]).most_common(1)[0][0] if slot.get("raw_lines") else slot["text"]


def page_lines(page, pk, pr, s):
    """s = settings dict: tau, switch, delta (None = no router), c (None = global tau)."""
    cands = []
    for slot, k, r in zip(page["slots"], pk, pr if pr is not None else [None] * len(pk)):
        text, name, conf = slot["text"], slot["name"], float(k)
        v = slot.get("verifier")
        if s["delta"] is not None and r is not None and r > k + s["delta"]:
            text = raw_rep(slot); name = text.split()[0] if text.split() else name; conf = float(r)
        elif s["switch"] is not None and v and v["choice"] not in (None, "NONE") and v["p_choice"] >= s["switch"]:
            rest = slot["text"][len(slot["name"]):].strip() if slot["text"].startswith(slot["name"]) else " ".join(slot["text"].split()[1:])
            text, name = (v["choice"] + " " + rest).strip(), v["choice"]
        cands.append((Slot(name=name, text=text, features=slot["features"]), conf))
    if s["c"] is None:
        keep = [conf >= s["tau"] for _, conf in cands]
    else:
        order = sorted(range(len(cands)), key=lambda i: -cands[i][1])
        total = sum(conf for _, conf in cands)
        best_j, best_v, run = 0, 0.0, 0.0
        for j, i in enumerate(order, 1):
            run += cands[i][1]
            value = 2 * run / (j + total + s["c"])
            if value > best_v:
                best_j, best_v = j, value
        chosen = set(order[:best_j])
        keep = [i in chosen for i in range(len(cands))]
    return finalize([c for c, _ in cands], keep)


def score(pages, pks, prs, s, annotations):
    tp = p = g = 0
    for page, pk, pr in zip(pages, pks, prs):
        a, b, c = page_score(_golds(annotations[page["key"]].get("medications") or []), page_lines(page, pk, pr, s))
        tp += a; p += b; g += c
    return 2 * tp / (p + g), tp / max(p, 1), tp / g


def tune(pages, pks, prs, mode, annotations):
    best = (-1.0, None)
    base_grid = [{"tau": t, "switch": w, "delta": None, "c": None} for t in TAUS for w in SWITCHES]
    for s in base_grid:
        f = score(pages, pks, prs, s, annotations)[0]
        if f > best[0]:
            best = (f, s)
    if mode == "base":
        return best[1]
    tau0, switch0 = best[1]["tau"], best[1]["switch"]
    grid = []
    deltas = DELTAS if "router" in mode else [None]
    for d in deltas:
        if "ef1" in mode:
            grid += [{"tau": tau0, "switch": switch0, "delta": d, "c": c} for c in CS]
        else:
            grid += [{"tau": t, "switch": switch0, "delta": d, "c": None} for t in (tau0 - 0.05, tau0 - 0.025, tau0, tau0 + 0.025, tau0 + 0.05)]
    best = (-1.0, None)
    for s in grid:
        f = score(pages, pks, prs, s, annotations)[0]
        if f > best[0]:
            best = (f, s)
    return best[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--modes", default="base,ef1,router,router_ef1")
    parser.add_argument("--extra-features", default="")
    parser.add_argument("--baseline", type=Path, default=Path("outputs/cheap9/decide_vt/test_eval/per_medication.csv"))
    args = parser.parse_args()
    EXTRA[:] = [k for k in args.extra_features.split(",") if k]
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    load = lambda p: [json.loads(l) for l in p.read_text().split("\n") if l.strip()]
    dev, test = load(args.dev_slots), load(args.test_slots)
    width = len(BASE) + len(EXTRA) + 3 + len(VERIFIER)
    feats = lambda pages: [np.array([features(s, True) for s in p["slots"]]).reshape(-1, width) for p in pages]
    Xd, Xt = feats(dev), feats(test)
    yk = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in dev]
    yr = [np.array([slot_label(Slot(text=raw_rep(s)), _golds(annotations[p["key"]].get("medications") or []))
                    for s in p["slots"]], dtype=float) for p in dev]
    folds = np.arange(len(dev)) % 5
    np.random.default_rng(0).shuffle(folds)
    args.outdir.mkdir(parents=True, exist_ok=True)
    result = {"extra_features": EXTRA, "router_raw_label_rate": float(np.concatenate(yr).mean()), "modes": {}}
    for mode in args.modes.split(","):
        use_router = "router" in mode
        tp = p = g = 0
        choices = []
        for f in range(5):
            tr = [i for i in range(len(dev)) if folds[i] != f]
            mk = fit(np.vstack([Xd[i] for i in tr]), np.concatenate([yk[i] for i in tr]))
            mr = fit(np.vstack([Xd[i] for i in tr]), np.concatenate([yr[i] for i in tr])) if use_router else None
            pk = lambda idx: predict(mk, Xd[idx])
            pr = lambda idx: predict(mr, Xd[idx]) if mr else None
            s = tune([dev[i] for i in tr], [pk(i) for i in tr], [pr(i) for i in tr], mode, annotations)
            choices.append(s)
            for i in range(len(dev)):
                if folds[i] == f:
                    a, b, c = page_score(_golds(annotations[dev[i]["key"]].get("medications") or []), page_lines(dev[i], pk(i), pr(i), s))
                    tp += a; p += b; g += c
        cv = {"f1": 2 * tp / (p + g), "precision": tp / p, "recall": tp / g, "fold_choices": choices}
        mk = fit(np.vstack(Xd), np.concatenate(yk))
        mr = fit(np.vstack(Xd), np.concatenate(yr)) if use_router else None
        s = tune(dev, [predict(mk, x) for x in Xd], [predict(mr, x) if mr else None for x in Xd], mode, annotations)
        out = args.outdir / mode
        out.mkdir(parents=True, exist_ok=True)
        with (out / "test_pred.jsonl").open("w", encoding="utf-8") as h:
            for page, x in zip(test, Xt):
                lines = page_lines(page, predict(mk, x), predict(mr, x) if mr else None, s)
                h.write(json.dumps({"key": page["key"], "image_filename": page["image_filename"],
                                    "gold_medications": page["gold_medications"], "full_text": lines, "error": ""},
                                   ensure_ascii=False) + "\n")
        subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(out / "test_pred.jsonl"),
                        "--outdir", str(out / "test_eval"), "--gold-from-annotations", "--name-match", "canonical",
                        "--safety-lexicon", "data/drug_lexicon_v2_external.txt", "--synth-data-dir", "data/SynthPresMerged",
                        "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json", "--split", "test",
                        "--bootstrap", "1000"], check=True, stdout=subprocess.DEVNULL)
        res = json.loads((out / "test_eval/results.json").read_text())
        o = res["overall"]
        paired = subprocess.run([sys.executable, "compare_models_bootstrap.py", "--a", str(out / "test_eval/per_medication.csv"),
                                 "--b", str(args.baseline)], capture_output=True, text=True)
        try:
            d = json.loads(paired.stdout)["exact"]
            pair = {"diff": d["diff_a_minus_b"], "ci": d["diff_95ci"], "p": d["p_two_sided"]}
        except Exception:
            pair = {"error": paired.stderr[-300:]}
        result["modes"][mode] = {"dev_cv": cv, "settings": s, "test": {
            "f1": o["name_f1"], "precision": o["name_precision"], "recall": o["name_recall"],
            "wrong_real_drug_per_line": (o.get("safety") or {}).get("wrong_real_drug_per_predicted_line")}, "paired_vs_baseline": pair}
        print(mode, json.dumps({"dev_cv_f1": round(cv["f1"], 4), "test": result["modes"][mode]["test"], "paired": pair}), flush=True)
    result["dev_best_mode"] = max(result["modes"], key=lambda m: result["modes"][m]["dev_cv"]["f1"])
    (args.outdir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print("dev-best mode:", result["dev_best_mode"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
