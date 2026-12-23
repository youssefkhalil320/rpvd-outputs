#!/usr/bin/env python3
"""Safety S-F: keep / flag / drop on the main system (outputs/safety/flag_class/PREREGISTRATION.md). Dev only.

Kept slots come from the main system's out-of-fold keep/drop decisions (slot_decide.py dev_oof_pred.jsonl, same
5 page folds). A flag model (L2 logistic, pre-registered features) predicts that a kept slot's asserted name is
not an exact gold match. Flagged slots output the raw spelling the readings agree on instead of the snapped name.
Per fold, the flag threshold is chosen on the other four folds: lowest wrong-drug among asserted lines subject to
F1 >= that folds' no-flag F1 - 1.0. Writes, out of fold:
  dev_all.jsonl       asserted + flagged lines (F1, non-inferiority)
  dev_asserted.jsonl  asserted lines only (wrong-drug among asserted lines)
  flag_stats.json     flag rate, flag precision, flagged-correct rate, chosen thresholds
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as evaluator
from rl_reward import _golds
from slot_decide import fit, predict
from slot_vote import Slot, finalize, page_score, slot_label

SLOTS = Path("outputs/cheap9/dev_slots_vt.jsonl")
OOF = Path("outputs/verifier_size/ref_r8b_dev/dev_oof_pred.jsonl")  # reproduces cheap9 dev 62.59 / 26.42
OUT = Path("outputs/safety/flag_class")
FEATS = ["dist", "margin", "raw_agreement", "support", "snapped", "log_freq"]
VFEATS = ["v_none", "v_raw"]
GRID = [None] + [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]


def asserted(slot: dict, switch) -> tuple[str, str]:
    text, name = slot["text"], slot["name"]
    v = slot.get("verifier")
    if switch is not None and v and v["choice"] not in (None, "NONE") and v["p_choice"] >= switch:
        rest = text[len(name):].strip() if text.startswith(name) else " ".join(text.split()[1:])
        text, name = (v["choice"] + " " + rest).strip(), v["choice"]
    return text, name


def raw_spelling(slot: dict) -> str:
    raws = [r.strip() for r in slot.get("raw_lines") or [] if r.strip()]
    return Counter(raws).most_common(1)[0][0] if raws else slot["text"]


def page_items(page: dict, oof: dict, annotations: dict) -> list[dict]:
    golds = _golds(annotations[page["key"]].get("medications") or [])
    items = []
    for s, p in zip(page["slots"], oof["slot_probs"]):
        if p < oof["tau"]:
            continue
        text, name = asserted(s, oof["switch"])
        correct = slot_label(Slot(name=name, text=text, features=s["features"]), golds)
        x = [float(s["features"][k]) for k in FEATS] + [float(s["verifier"][k]) for k in VFEATS]
        items.append({"slot": s, "text": text, "name": name, "raw": raw_spelling(s), "correct": correct, "x": x})
    return items


def lines(items, flags) -> tuple[list[str], list[str]]:
    slots, kinds = [], []
    for it, f in zip(items, flags):
        if f:
            slots.append(Slot(name="", text=it["raw"], features=it["slot"]["features"]))
        else:
            slots.append(Slot(name=it["name"], text=it["text"], features=it["slot"]["features"]))
        kinds.append(f)
    all_lines = finalize(slots, [True] * len(slots))
    asserted_texts = {s.text for s, f in zip(slots, kinds) if not f}
    return all_lines, [l for l in all_lines if l in asserted_texts]


def score(pages, items_per_page, flags_per_page, annotations) -> tuple[float, float]:
    """F1 over all lines; wrong among asserted = asserted lines not exactly matching gold (selection proxy)."""
    tp = p = g = wrong = n_as = 0
    for page, items, flags in zip(pages, items_per_page, flags_per_page):
        golds = _golds(annotations[page["key"]].get("medications") or [])
        all_l, as_l = lines(items, flags)
        a, b, c = page_score(golds, all_l)
        tp += a; p += b; g += c
        ta, pa, _ = page_score(golds, as_l)
        wrong += pa - ta; n_as += pa
    return 2 * tp / max(p + g, 1), wrong / max(n_as, 1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    pages = [json.loads(l) for l in SLOTS.read_text().splitlines() if l.strip()]
    oof = {r["key"]: r for r in (json.loads(l) for l in OOF.read_text().splitlines() if l.strip())}
    items = [page_items(pg, oof[pg["key"]], annotations) for pg in pages]
    folds = np.arange(len(pages)) % 5
    np.random.default_rng(0).shuffle(folds)  # the keep/drop folds of slot_decide.py
    out_flags = [None] * len(pages)
    chosen = []
    for f in range(5):
        tr = [i for i in range(len(pages)) if folds[i] != f]
        X = np.array([it["x"] for i in tr for it in items[i]]); y = np.array([1 - it["correct"] for i in tr for it in items[i]], float)
        model = fit(X, y)
        q = {i: (predict(model, np.array([it["x"] for it in items[i]]).reshape(-1, X.shape[1])) if items[i] else np.array([]))
             for i in range(len(pages))}
        base_f1, _ = score([pages[i] for i in tr], [items[i] for i in tr], [[False] * len(items[i]) for i in tr], annotations)
        best = None
        for t in GRID:
            fl = [[False] * len(items[i]) if t is None else list(q[i] >= t) for i in tr]
            f1, wd = score([pages[i] for i in tr], [items[i] for i in tr], fl, annotations)
            if f1 >= base_f1 - 0.010 and (best is None or wd < best[1] - 1e-12):
                best = (t, wd, f1)
        chosen.append({"fold": f, "threshold": best[0], "train_wrong_asserted": round(best[1], 4),
                       "train_f1": round(best[2], 4), "train_f1_noflag": round(base_f1, 4),
                       "weights": dict(zip(FEATS + VFEATS, np.round(model[2], 3).tolist()))})
        for i in range(len(pages)):
            if folds[i] == f:
                out_flags[i] = [False] * len(items[i]) if best[0] is None else [bool(v) for v in q[i] >= best[0]]

    n_kept = sum(len(it) for it in items)
    flagged = [(it, fl) for its, fls in zip(items, out_flags) for it, fl in zip(its, fls) if fl]
    stats = {"kept_slots": n_kept, "flagged": len(flagged), "flag_rate": round(len(flagged) / max(n_kept, 1), 4),
             "flagged_correct": sum(it["correct"] for it, _ in flagged),
             "flag_precision": round(1 - sum(it["correct"] for it, _ in flagged) / max(len(flagged), 1), 4),
             "kept_wrong_total": sum(1 - it["correct"] for its in items for it in its),
             "folds": chosen}
    with (OUT / "dev_all.jsonl").open("w") as fa, (OUT / "dev_asserted.jsonl").open("w") as fs:
        for pg, its, fls in zip(pages, items, out_flags):
            all_l, as_l = lines(its, fls)
            base = {"key": pg["key"], "image_filename": pg["image_filename"], "gold_medications": pg["gold_medications"], "error": ""}
            fa.write(json.dumps({**base, "full_text": all_l}, ensure_ascii=False) + "\n")
            fs.write(json.dumps({**base, "full_text": as_l}, ensure_ascii=False) + "\n")
    (OUT / "flag_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
