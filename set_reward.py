#!/usr/bin/env python3
"""Set-level (decision-aware) reward for GRPO: credit each sampled answer for what it adds to the decision stage.

The decision stage reads a page several times, groups the readings into slots (slot_vote) and keeps the slots a
logistic keep/drop model trusts (slot_decide, without the verifier here so the reward stays cheap). For a group of
sampled answers to one training page, the set reward of answer i is its leave-one-out contribution:

    marginal_i = F1(decision on all answers) - F1(decision on all answers except i)

computed with page-level name F1 against the page's gold drugs. GRPO then uses r_i + weight * marginal_i.

The keep/drop model used inside the reward is fitted on TRAINING pages only: slots built from cross-fitted readings
(outputs/crossfit2: readers trained on one half of train, reading the other half), so no dev label is used.

    fit      build cross-fitted train slots, fit the keep/drop model + threshold, write --model
    pretest  on cross-fitted train groups of 8 samples, compare the standard reward with the combined reward
             (within-group Spearman, advantage sign flips, best-sample changes); exits 1 when the median Spearman
             is >= --max-spearman, so a dependent RL job does not start (a near-copy reward changes nothing).
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

import numpy as np

import slot_vote
from rl_reward import _golds, image_reward
from slot_decide import choose, features, fit, predict
from slot_vote import finalize, page_score

PARAMS, CLUSTER = (0.1, 0.2, 0.5, 0.0), 0.0  # the decision stage's fixed slot settings (--fixed 0.1,0.2,0.5,0.0,0)
LEXICON = Path("data/drug_lexicon_v3_train.txt")


class SetScorer:
    def __init__(self, model_path: Path):
        slot_vote.PARSE[0] = slot_vote.robust
        self.voter, _ = slot_vote.setup(LEXICON)
        self.voter.pool = False
        m = json.loads(model_path.read_text())
        self.model = (np.array(m["mu"]), np.array(m["sd"]), np.array(m["w"]), m["b"])
        self.tau = m["tau"]

    def page_f1(self, answers, golds) -> float:
        slots = self.voter.build(answers, PARAMS, CLUSTER)
        if not slots:
            return 1.0 if not golds else 0.0
        for s in slots:
            s.features["page_slots"] = len(slots)
        X = np.array([features({"features": s.features}, False) for s in slots])
        keep = predict(self.model, X) >= self.tau
        tp, p, g = page_score(golds, finalize(slots, list(keep)))
        return 1.0 if p + g == 0 else 2 * tp / (p + g)

    def shapley(self, texts: list[str], medications, permutations: int = 8, seed: int = 0) -> list[float]:
        """Monte-Carlo Shapley value of each answer for the decision stage's page F1: average gain when the answer
        joins the answers before it in a random order. Small coalitions make single answers matter more often."""
        import random

        golds = _golds(medications)
        answers = [slot_vote.robust(t) for t in texts]
        rng = random.Random(seed)
        value = [0.0] * len(answers)
        for _ in range(permutations):
            order = list(range(len(answers)))
            rng.shuffle(order)
            current = [None] * len(answers)
            before = self.page_f1(current, golds)
            for i in order:
                if answers[i] is None:
                    continue
                current[i] = answers[i]
                after = self.page_f1(current, golds)
                value[i] += (after - before) / permutations
                before = after
        return value

    def credit(self, texts, medications, mode: str = "loo") -> list[float]:
        return self.shapley(texts, medications) if mode == "shapley" else self.marginal(texts, medications)

    def marginal(self, texts: list[str], medications) -> list[float]:
        golds = _golds(medications)
        answers = [slot_vote.robust(t) for t in texts]
        full = self.page_f1(answers, golds)
        out = []
        for i in range(len(answers)):
            if answers[i] is None:  # an unparseable answer adds nothing; image_reward already scores it 0
                out.append(0.0)
                continue
            rest = list(answers); rest[i] = None
            out.append(full - self.page_f1(rest, golds))
        return out


def crossfit_groups(pattern: str, n: int):
    rows = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    return [(r, [r["greedy"]] + r["samples"][:n]) for r in rows.values()]


def cmd_fit(args) -> int:
    slot_vote.PARSE[0] = slot_vote.robust
    voter, _ = slot_vote.setup(LEXICON)
    voter.pool = False
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(args.annotations.read_text())}
    pages = []
    for r, texts in crossfit_groups(args.answers, 8):
        golds = _golds(annotations[r["key"]].get("medications") or [])
        slots = voter.build([slot_vote.robust(t) for t in texts], PARAMS, CLUSTER)
        for s in slots:
            s.features["page_slots"] = len(slots)
        pages.append({"key": r["key"], "slots": [{"text": s.text, "name": s.name, "features": s.features,
                                                   "label": slot_vote.slot_label(s, golds)} for s in slots]})
    X = [np.array([features(s, False) for s in p["slots"]]).reshape(-1, 14) for p in pages]
    y = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in pages]
    model = fit(np.vstack(X), np.concatenate(y))
    tau, _, f1 = choose(pages, [predict(model, x) for x in X], annotations, False)
    mu, sd, w, b = model
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.model.write_text(json.dumps({"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b), "tau": tau,
                                      "train_pages": len(pages), "train_in_sample_f1": f1}, indent=1))
    print(f"fitted on {len(pages)} cross-fitted train pages: tau {tau:.3f}, in-sample F1 {f1:.4f}")
    return 0


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return 1.0
    return float(np.corrcoef(ra, rb)[0, 1])


def cmd_pretest(args) -> int:
    from postprocess_predictions import load_lexicon
    import rl_reward

    rl_reward.set_name_match("canonical")
    lexicon = load_lexicon(Path("data/drug_lexicon_v2_train.txt"))
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(args.annotations.read_text())}
    scorer = SetScorer(args.model)
    rhos, flips, best_changed, nonzero = [], [], [], []
    for r, texts in crossfit_groups(args.answers, 16):
        meds = annotations[r["key"]].get("medications") or []
        group = texts[1:9]  # 8 sampled answers, as one GRPO group
        base = np.array([image_reward(t, meds, lexicon, 0.45).total for t in group])
        if base.std() < 1e-6:
            continue  # GRPO skips groups without spread
        marg = np.array(scorer.credit(group, meds, args.credit))
        comb = base + args.weight * marg
        nonzero.append(float(np.mean(marg != 0)))
        rhos.append(spearman(base, comb))
        adv_b = (base - base.mean()) / (base.std() + 1e-4)
        adv_c = (comb - comb.mean()) / (comb.std() + 1e-4)
        flips.append(float(np.mean(np.sign(adv_b) != np.sign(adv_c))))
        best_changed.append(float(np.argmax(base) != np.argmax(comb)))
    med = statistics.median(rhos)
    report = {"groups": len(rhos), "weight": args.weight, "credit": args.credit, "median_spearman": med, "mean_spearman": float(np.mean(rhos)),
              "advantage_sign_flips": float(np.mean(flips)), "best_sample_changed": float(np.mean(best_changed)),
              "answers_with_nonzero_marginal": float(np.mean(nonzero)), "max_spearman": args.max_spearman,
              "go": med < args.max_spearman}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0 if report["go"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "pretest"):
        p = sub.add_parser(name)
        p.add_argument("--answers", default="outputs/crossfit2/fold*_heldout_s*.jsonl")
        p.add_argument("--annotations", type=Path, default=Path("normalized_gold_v3_corrected/merged_normalized_gold_annotations.json"))
        p.add_argument("--model", type=Path, default=Path("outputs/novel/set_reward/selector.json"))
    pre = sub.choices["pretest"]
    pre.add_argument("--weight", type=float, default=1.0)
    pre.add_argument("--credit", choices=("loo", "shapley"), default="loo")
    pre.add_argument("--max-spearman", type=float, default=0.95)
    pre.add_argument("--out", type=Path, default=Path("outputs/novel/set_reward/pretest.json"))
    args = parser.parse_args()
    return cmd_fit(args) if args.cmd == "fit" else cmd_pretest(args)


if __name__ == "__main__":
    sys.exit(main())
