#!/usr/bin/env python3
"""Experiment A: why new slot coverage does not become F1 (DEV only, no test pages are read).

For the main system and each coverage variant, keep-probabilities are OUT-OF-FOLD: same 5 page folds, same logistic
keep/drop model and same tau/switch search as decide_plus.py base mode (each fold's model and settings are chosen on the
other four folds). Outputs:
  - records for every newly covered dev drug (vs the main system): support k/9, keep-probability, kept, verifier
    top-option probability, list-match distance; and the same for every correct slot of the main system
  - panel data: support histogram (new coverage vs all correct slots); P(correct | k) and P(kept | k) on main dev slots
  - harvestable bound: dev F1 if the newly covered correct slots were force-kept (oracle) vs keeping every dropped slot
    that shares their support level (what a support-based selector would have to do)
  - standardized keep/drop coefficients and out-of-fold permutation importance (drop in log-likelihood)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as evaluator
from decide_plus import page_lines, tune
from rl_reward import _golds, _match
from slot_decide import BASE, VERIFIER, features, fit, predict
from slot_vote import Slot, finalize, page_score

NAMES = BASE + ["support^2", "support*dist", "rel_position"] + VERIFIER


def load(p: Path):
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()]


def oof(pages, annotations):
    """Out-of-fold keep-probabilities and settings, exactly as decide_plus base mode."""
    X = [np.array([features(s, True) for s in p["slots"]]).reshape(-1, len(NAMES)) for p in pages]
    y = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in pages]
    folds = np.arange(len(pages)) % 5
    np.random.default_rng(0).shuffle(folds)
    probs, settings, fold_of = [None] * len(pages), [None] * len(pages), folds
    for f in range(5):
        tr = [i for i in range(len(pages)) if folds[i] != f]
        m = fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        s = tune([pages[i] for i in tr], [predict(m, X[i]) for i in tr], [None] * len(tr), "base", annotations)
        for i in range(len(pages)):
            if folds[i] == f:
                probs[i], settings[i] = predict(m, X[i]), s
    return X, y, probs, settings, fold_of


def lines_with_override(page, pk, s, force: set[int]):
    """decide_plus page_lines with slots in `force` kept regardless of their keep-probability."""
    pk = [1.0 if j in force else float(p) for j, p in enumerate(pk)]
    return page_lines(page, pk, None, s)


def f1(pages, probs, settings, annotations, force=None):
    tp = p = g = 0
    for i, page in enumerate(pages):
        golds = _golds(annotations[page["key"]].get("medications") or [])
        a, b, c = page_score(golds, lines_with_override(page, probs[i], settings[i], (force or {}).get(i, set())))
        tp += a; p += b; g += c
    return {"f1": 2 * tp / (p + g), "precision": tp / max(p, 1), "recall": tp / g, "lines": p}


def covering(pages, annotations):
    """{(key, gold index): slot index} for gold drugs some slot names exactly."""
    out = {}
    for i, page in enumerate(pages):
        golds = _golds(annotations[page["key"]].get("medications") or [])
        pairs, _, _ = _match(golds, [s["text"] for s in page["slots"]])
        for g, pred, kind in pairs:
            if kind == "EXACT":
                out[(page["key"], g.index)] = (i, pred.index)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main", type=Path, default=Path("outputs/cheap9/dev_slots_vt.jsonl"))
    parser.add_argument("--variants", nargs="+", default=[
        "setrl=outputs/novel/pipeline/8b_setrl_shap_w1/dev_slots_vt.jsonl",
        "tta=outputs/novel/pipeline/8b_tta/dev_slots_vt.jsonl",
        "setrl_tta=outputs/novel/pipeline/8b_setrl_tta/dev_slots_vt.jsonl"])
    parser.add_argument("--out", type=Path, default=Path("outputs/novel/absorption/absorption_dev.json"))
    parser.add_argument("--permutations", type=int, default=20)
    args = parser.parse_args()
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    report = {"note": "dev only; keep-probabilities out-of-fold (5 folds, decide_plus base)"}

    main_pages = load(args.main)
    Xm, ym, pm, sm, folds = oof(main_pages, annotations)
    main_cov = covering(main_pages, annotations)
    report["main"] = {"oof": f1(main_pages, pm, sm, annotations), "covered": len(main_cov)}

    def slot_rec(pages, probs, settings, i, j):
        s = pages[i]["slots"][j]
        v = s.get("verifier") or {}
        return {"support_n": s["features"]["support_n"], "p_keep": float(probs[i][j]),
                "kept": bool(probs[i][j] >= settings[i]["tau"]), "label": s["label"],
                "v_top": v.get("v_top"), "v_p_choice": v.get("p_choice"), "dist": s["features"]["dist"],
                "snapped": s["features"]["snapped"]}

    correct_main = [slot_rec(main_pages, pm, sm, i, j) for i, p in enumerate(main_pages)
                    for j, s in enumerate(p["slots"]) if s["label"] == 1]
    all_main = [slot_rec(main_pages, pm, sm, i, j) for i, p in enumerate(main_pages) for j in range(len(p["slots"]))]

    # Panel 2: P(correct | k), P(kept | k) on main dev slots (k = readings out of 9 that produced the slot)
    by_k = defaultdict(list)
    for r in all_main:
        by_k[r["support_n"]].append(r)
    report["panel2_main_by_support"] = {k: {"slots": len(v), "p_correct": float(np.mean([r["label"] for r in v])),
                                            "p_kept": float(np.mean([r["kept"] for r in v])),
                                            "p_correct_given_kept": float(np.mean([r["label"] for r in v if r["kept"]])) if any(r["kept"] for r in v) else None,
                                            "p_correct_given_dropped": float(np.mean([r["label"] for r in v if not r["kept"]])) if any(not r["kept"] for r in v) else None,
                                            "mean_p_keep": float(np.mean([r["p_keep"] for r in v]))}
                                        for k, v in sorted(by_k.items())}
    report["panel1_correct_main_support"] = dict(sorted(Counter(r["support_n"] for r in correct_main).items()))
    report["correct_main_summary"] = {"n": len(correct_main), "kept_rate": float(np.mean([r["kept"] for r in correct_main])),
                                      "median_support": float(np.median([r["support_n"] for r in correct_main]))}

    report["variants"] = {}
    for spec in args.variants:
        name, path = spec.split("=", 1)
        pages = load(Path(path))
        assert [p["key"] for p in pages] == [p["key"] for p in main_pages], "page order differs from main"
        _, _, pv, sv, _ = oof(pages, annotations)
        cov = covering(pages, annotations)
        new = {g: ij for g, ij in cov.items() if g not in main_cov}
        recs = [slot_rec(pages, pv, sv, i, j) for i, j in new.values()]
        base = f1(pages, pv, sv, annotations)
        # oracle: force-keep exactly the newly covered correct slots
        force = defaultdict(set)
        for i, j in new.values():
            force[i].add(j)
        oracle = f1(pages, pv, sv, annotations, force)
        # support-profile rule: keep every dropped slot whose support level appears among the dropped new slots
        dropped_levels = sorted({r["support_n"] for r in recs if not r["kept"]})
        prof = defaultdict(set)
        n_forced = n_forced_correct = 0
        for i, p in enumerate(pages):
            for j, s in enumerate(p["slots"]):
                if pv[i][j] < sv[i]["tau"] and s["features"]["support_n"] in dropped_levels:
                    prof[i].add(j); n_forced += 1; n_forced_correct += s["label"]
        profile = f1(pages, pv, sv, annotations, prof)
        # per-level version: keep dropped slots with support == k (k = 1, 2, 3)
        per_level = {}
        for k in (1, 2, 3):
            fk = defaultdict(set)
            for i, p in enumerate(pages):
                for j, s in enumerate(p["slots"]):
                    if pv[i][j] < sv[i]["tau"] and s["features"]["support_n"] == k:
                        fk[i].add(j)
            per_level[k] = f1(pages, pv, sv, annotations, fk)
        report["variants"][name] = {
            "new_drugs": len(new), "new_kept_rate": float(np.mean([r["kept"] for r in recs])) if recs else None,
            "new_support_hist": dict(sorted(Counter(r["support_n"] for r in recs).items())),
            "new_median_support": float(np.median([r["support_n"] for r in recs])) if recs else None,
            "new_mean_p_keep": float(np.mean([r["p_keep"] for r in recs])) if recs else None,
            "new_mean_v_top": float(np.mean([r["v_top"] for r in recs if r["v_top"] is not None])) if recs else None,
            "new_mean_dist": float(np.mean([r["dist"] for r in recs])) if recs else None,
            "records": recs,
            "oof_dev": base, "oracle_keep_new": oracle, "oracle_gain": oracle["f1"] - base["f1"],
            "support_profile_levels": dropped_levels, "support_profile_forced": n_forced,
            "support_profile_forced_correct": n_forced_correct, "support_profile_keep": profile,
            "support_profile_gain": profile["f1"] - base["f1"],
            "keep_all_dropped_at_level": {k: {**v, "gain": v["f1"] - base["f1"]} for k, v in per_level.items()}}

    # coefficients: model fit on all main dev (standardized features, so weights are comparable)
    mu, sd, w, b = fit(np.vstack(Xm), np.concatenate(ym))
    report["standardized_coefficients"] = dict(sorted(zip(NAMES, map(float, w)), key=lambda t: -abs(t[1])))
    # OOF permutation importance: mean drop in held-out log-likelihood per slot when a feature is shuffled
    rng = np.random.default_rng(1)
    def oof_ll(perm_col=None):
        total, n = 0.0, 0
        for f in range(5):
            tr = [i for i in range(len(main_pages)) if folds[i] != f]
            te = [i for i in range(len(main_pages)) if folds[i] == f]
            m = models[f]
            Xte = np.vstack([Xm[i] for i in te]); yte = np.concatenate([ym[i] for i in te])
            if perm_col is not None:
                Xte = Xte.copy(); Xte[:, perm_col] = rng.permutation(Xte[:, perm_col])
            p = np.clip(predict(m, Xte), 1e-6, 1 - 1e-6)
            total += float(np.sum(yte * np.log(p) + (1 - yte) * np.log(1 - p))); n += len(yte)
        return total / n
    models = [fit(np.vstack([Xm[i] for i in range(len(main_pages)) if folds[i] != f]),
                  np.concatenate([ym[i] for i in range(len(main_pages)) if folds[i] != f])) for f in range(5)]
    base_ll = oof_ll()
    imp = {}
    for c, name in enumerate(NAMES):
        imp[name] = float(base_ll - np.mean([oof_ll(c) for _ in range(args.permutations)]))
    report["oof_loglik"] = base_ll
    report["permutation_importance"] = dict(sorted(imp.items(), key=lambda t: -t[1]))
    # support-family share of importance
    fam = {"support", "support^2", "support*dist", "raw_agreement", "in_greedy", "entry_agreement"}
    pos = {k: max(v, 0) for k, v in imp.items()}
    report["support_family_share"] = sum(v for k, v in pos.items() if k in fam) / max(sum(pos.values()), 1e-9)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))
    slim = {k: v for k, v in report.items() if k != "variants"}
    slim["variants"] = {n: {k: v for k, v in d.items() if k != "records"} for n, d in report["variants"].items()}
    print(json.dumps(slim, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
