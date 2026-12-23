#!/usr/bin/env python3
"""Cardinality-aware selection (dev CV test): slots are kept by the classifier (p >= tau) as before; then, if a
page has fewer kept lines than its expected drug count K, the best remaining slots with p >= tau_low are added
until K is reached. K = median number of lines in the page's readings (or the number of detected line boxes).
tau and the switch threshold come from slot_decide.choose on the training folds; tau_low and the K estimator are
chosen on the training folds too (5-fold page CV), so the dev number is out-of-fold."""
import json, glob, statistics, numpy as np
from pathlib import Path
import evaluate_real_fields_from_fulltext as ev
ev.NAME_MATCH = "canonical"
from rl_reward import _golds
from search_vote import parse
from slot_decide import BASE, VERIFIER, features, fit, predict, choose, page_lines, page_score

A = {Path(a["image_filename"]).stem: a for a in json.load(open("normalized_gold_v1/merged_normalized_gold_annotations.json"))}
dev = [json.loads(l) for l in open("outputs/more_samples/c3_rl16_sft16/dev_slots_vt.jsonl")]
ans = {json.loads(l)["key"]: json.loads(l) for l in open("outputs/more_samples/c3_rl16_sft16/dev_answers.jsonl")}
boxes = {}
for f in glob.glob("outputs/multiview/detect_dev_s*.jsonl"):
    for r in map(json.loads, open(f)):
        boxes[r["key"]] = len(r["boxes"])
K = {"answers": {}, "boxes": boxes}
for k, r in ans.items():
    sizes = [len(a) for a in (parse(t) for t in [r["greedy"]] + r["samples"]) if a]
    K["answers"][k] = statistics.median(sizes) if sizes else 0
W = len(BASE) + 3 + len(VERIFIER)
X = [np.array([features(s, True) for s in p["slots"]]).reshape(-1, W) for p in dev]
y = [np.array([s["label"] for s in p["slots"]], float) for p in dev]

def lines_with_card(page, probs, tau, switch, tau_low, kest):
    if tau_low is None:
        return page_lines(page, probs, tau, switch)
    base = page_lines(page, probs, tau, switch)
    k = int(round(K[kest].get(page["key"], 0)))
    if len(base) >= k:
        return base
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    extra = [i for i in order if tau_low <= probs[i] < tau][: max(0, k - len(base))]
    p2 = np.array(probs, dtype=float).copy()
    for i in extra:
        p2[i] = tau  # promote
    return page_lines(page, p2, tau, switch)

def f1(pages, probs, tau, switch, tau_low, kest):
    tp = p = g = 0
    for page, pr in zip(pages, probs):
        a, b, c = page_score(_golds(A[page["key"]]["medications"] or []), lines_with_card(page, pr, tau, switch, tau_low, kest))
        tp += a; p += b; g += c
    return 2 * tp / (p + g), tp / max(p, 1), tp / g

folds = np.arange(len(dev)) % 5
np.random.default_rng(0).shuffle(folds)
results = {}
for variant in ("none", "answers", "boxes"):
    tp = p = g = 0
    for f in range(5):
        tr = [i for i in range(len(dev)) if folds[i] != f]; te = [i for i in range(len(dev)) if folds[i] == f]
        m = fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        trp = [predict(m, X[i]) for i in tr]
        tau, sw, _ = choose([dev[i] for i in tr], trp, A, True)
        tl = None
        if variant != "none":
            best = (-1, None)
            for cand in [None] + list(np.arange(0.02, tau, 0.02)):
                s = f1([dev[i] for i in tr], trp, tau, sw, cand, variant)[0]
                if s > best[0]: best = (s, cand)
            tl = best[1]
        for i in te:
            a, b, c = page_score(_golds(A[dev[i]["key"]]["medications"] or []), lines_with_card(dev[i], predict(m, X[i]), tau, sw, tl, variant))
            tp += a; p += b; g += c
    results[variant] = (2 * tp / (p + g), tp / p, tp / g)
    print(f"{variant:8s} dev CV F1 {100*results[variant][0]:.2f}  P {100*results[variant][1]:.1f}  R {100*results[variant][2]:.1f}", flush=True)
