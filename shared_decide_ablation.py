#!/usr/bin/env python3
"""Step 14b (dev only): one keep/drop classifier for every reader. 5-fold by page on dev (same folds as
slot_decide.py). 'own': fit + tau/switch on the reader's own training folds (the paper's per-reader refit, = its
dev_cv F1). 'shared': fit + tau/switch on the main 8B reader's slots of the training folds, applied unchanged
to the reader's held-out fold. Writes outputs/final_gaps/shared_decide_dev.json."""
import json
from pathlib import Path
import numpy as np
import evaluate_real_fields_from_fulltext as ev
import slot_decide as sd
from rl_reward import _golds
from slot_vote import page_score
ev.NAME_MATCH = "canonical"
ann = {Path(a["image_filename"]).stem: a for a in json.loads(Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
load = lambda p: {r["key"]: r for r in (json.loads(l) for l in Path(p).read_text().split("\n") if l.strip())}
W = 18
def XY(page): return np.array([sd.features(s, True) for s in page["slots"]]).reshape(-1, W), np.array([s["label"] for s in page["slots"]], float)
ref = load("outputs/cheap9/dev_slots_vt.jsonl")
R = {"RPVD-8B (main, 9 readings)": "outputs/cheap9", "RPVD-2B": "outputs/generality/pipeline/2b_rl", "RPVD-4B": "outputs/generality/pipeline/4b_rl",
     "RPVD-G4B": "outputs/paper/pipeline/gemma3_4b_full_rl", "Qwen3-VL-2B zs": "outputs/generality/pipeline/zs_qwen3vl_2b",
     "Qwen3-VL-4B zs": "outputs/generality/pipeline/zs_qwen3vl_4b", "Qwen3-VL-8B zs": "outputs/generality/pipeline/zs_qwen3vl_8b",
     "InternVL3.5-8B zs": "outputs/generality/pipeline/zs_internvl35_8b", "Gemma-3-12B zs": "outputs/generality/pipeline/zs_gemma3_12b",
     "Gemma-3-27B zs": "outputs/generality/pipeline/zs_gemma3_27b", "Gemma-4-31B zs": "outputs/generality/pipeline/zs_gemma4_31b",
     "Haiku 5.5": "outputs/generality/pipeline/closed_haiku55", "GPT-6.2 Astra (1 reading)": "outputs/safety/astra_verifier"}
out = {}
for name, d in R.items():
    pages = list(load(d + "/dev_slots_vt.jsonl").values())
    folds = np.arange(len(pages)) % 5; np.random.default_rng(0).shuffle(folds)
    res = {}
    for mode in ("own", "shared"):
        tp = p = g = 0
        for f in range(5):
            tr = [pages[i] for i in range(len(pages)) if folds[i] != f]
            src = tr if mode == "own" else [ref[x["key"]] for x in tr if x["key"] in ref]
            xy = [XY(x) for x in src]
            model = sd.fit(np.vstack([a for a, _ in xy]), np.concatenate([b for _, b in xy]))
            tau, sw, _ = sd.choose(src, [sd.predict(model, a) for a, _ in xy], ann, True)
            for i in range(len(pages)):
                if folds[i] == f:
                    pg = pages[i]; probs = sd.predict(model, XY(pg)[0])
                    a, b, c = page_score(_golds(ann[pg["key"]].get("medications") or []), sd.page_lines(pg, probs, tau, sw))
                    tp += a; p += b; g += c
        res[mode] = 100 * 2 * tp / (p + g)
    res["delta"] = res["shared"] - res["own"]; out[name] = res
    print(f"{name:30s} own {res['own']:.2f}  shared {res['shared']:.2f}  delta {res['delta']:+.2f}", flush=True)
json.dump(out, open("outputs/final_gaps/shared_decide_dev.json", "w"), indent=1)
