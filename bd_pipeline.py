#!/usr/bin/env python3
"""Decision stage on Doctor's Handwritten Prescription BD (word crops, one medicine name per crop, 78-name list).

Same recipe as the prescription pipeline, at crop level:
  slots     each of the 9 readings is snapped to the 78-name list (normalised Levenshtein, threshold tuned on val);
            readings that name the same entry form a slot (unsnapped readings form raw slots). Slot features: support,
            in_greedy, snapped, dist, margin, raw_agreement, slots on the crop.
  items     verifier multiple-choice items per slot (up to 7 list candidates + the raw reading, shuffled, + NONE);
            on the train split they carry a target (training data for the BD verifier).
  merge     add verifier probabilities to slots.
  gate      8B greedy accuracy on VALIDATION only (pre-registered: drop the dataset if > 0.90).
  decide    systems scored on val (5-fold CV) and test (one look each): greedy raw, greedy+snap, vote, keep/drop
            without verifier, full (keep/drop + verifier) for every verifier given. Paired bootstrap vs greedy+snap.
Metrics: accuracy (correct / crops), precision (correct / answered), F1 (one gold per crop), wrong-drug rate
(answers that name a listed but wrong medicine / answers).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from slot_decide import fit, predict

LEX_SPLIT = "train"
NONE = "NONE"


def key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def clean(text: str) -> str:
    text = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    text = re.sub(r"^(the )?(word|answer|medicine( name)?)( is)?\s*[:\-]?\s*", "", text, flags=re.I)
    return text.strip(" \"'`*.:;,")


def load(p: Path):
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()]


class Lexicon:
    def __init__(self, names: list[str]):
        self.names = sorted(set(names))
        self.keys = [key(n) for n in self.names]

    def cands(self, text: str, limit: int = 7):
        k = key(text)
        if not k:
            return []
        return [(self.names[i], d) for _, d, i in process.extract(k, self.keys, scorer=Levenshtein.normalized_distance, limit=limit)]


def build_slots(row: dict, lex: Lexicon, threshold: float) -> list[dict]:
    readings = [clean(row["greedy"])] + [clean(s) for s in row["samples"]]
    groups = defaultdict(list)
    for j, r in enumerate(readings):
        c = lex.cands(r)
        snapped = bool(c) and c[0][1] <= threshold
        name = c[0][0] if snapped else (r.strip() or "<empty>")
        groups[(name, snapped)].append((j, r, c))
    slots = []
    n = len(readings)
    for (name, snapped), items in groups.items():
        raws = Counter(key(r) for _, r, _ in items)
        rep = Counter(r for _, r, _ in items).most_common(1)[0][0]
        c = lex.cands(rep, 7)
        dist = float(np.mean([next((d for e, d in cc if e == name), 1.0) for _, _, cc in items])) if snapped else 1.0
        margin = (c[1][1] - c[0][1]) if len(c) > 1 else 1.0
        pooled = {}
        for _, _, cc in items:
            for e, d in cc:
                pooled[e] = min(d, pooled.get(e, 9))
        slots.append({"name": name, "snapped": snapped, "raw": rep, "raw_lines": [r for _, r, _ in items],
                      "candidates": [{"entry": e, "dist": d} for e, d in sorted(pooled.items(), key=lambda t: t[1])[:7]],
                      "features": {"support": len(items) / n, "support_n": len(items), "in_greedy": float(any(j == 0 for j, _, _ in items)),
                                   "snapped": float(snapped), "dist": dist, "margin": margin,
                                   "raw_agreement": raws.most_common(1)[0][1] / len(items), "page_slots": len(groups)},
                      "label": int(snapped and key(name) == key(row["gold"]))})
    return slots


def options(slot: dict, k: str, index: int) -> list[str]:
    names, seen = [], set()
    for n in [c["entry"] for c in slot["candidates"]] + [slot["raw"]]:
        if key(n) and key(n) not in seen:
            seen.add(key(n)); names.append(n)
    random.Random(f"{k}:{index}").shuffle(names)
    return names + [NONE]


def cmd_slots(args) -> int:
    lex = Lexicon([r["gold"] for r in load(args.train_readings)]) if args.train_readings else None
    if lex is None:
        import bd_read
        lex = Lexicon([r["gold"] for r in bd_read.records(LEX_SPLIT)])
    for src, dst in zip(args.readings, args.outputs):
        with Path(dst).open("w") as out:
            for row in load(Path(src)):
                row["slots"] = build_slots(row, lex, args.threshold)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


def cmd_items(args) -> int:
    n = 0
    with args.output.open("w") as out:
        for row in load(args.slots):
            for i, s in enumerate(row["slots"]):
                opts = options(s, row["key"], i)
                tgt = next((j for j, o in enumerate(opts) if o != NONE and key(o) == key(row["gold"])), len(opts) - 1)
                out.write(json.dumps({"key": row["key"], "slot": i, "image": row["image"], "raw": s["raw"], "options": opts,
                                      "target": tgt, "support_n": s["features"]["support_n"]}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} items -> {args.output}")
    return 0


def cmd_merge(args) -> int:
    ans = {}
    for p in args.verifier_outputs:
        for r in load(p):
            ans[(r["key"], r["slot"])] = r
    miss = 0
    with args.output.open("w") as out:
        for row in load(args.slots):
            for i, s in enumerate(row["slots"]):
                r = ans.get((row["key"], i))
                if r is None:
                    miss += 1
                    s["verifier"] = {"choice": None, "p_choice": 0.0, "v_chosen": 0.0, "v_none": 0.0, "v_raw": 0.0}
                    continue
                p = dict(zip(r["options"], r["probs"]))
                choice = max(p, key=p.get)
                s["verifier"] = {"choice": choice, "p_choice": p[choice],
                                 "v_chosen": next((v for o, v in p.items() if o != NONE and key(o) == key(s["name"])), 0.0),
                                 "v_none": p.get(NONE, 0.0),
                                 "v_raw": next((v for o, v in p.items() if o != NONE and key(o) == key(s["raw"])), 0.0)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"merged, {miss} missing -> {args.output}")
    return 0


FEATS = ["support", "in_greedy", "snapped", "dist", "margin", "raw_agreement", "page_slots"]
VFEATS = ["v_chosen", "v_none", "p_choice"]


def X_of(row, use_v):
    out = []
    for s in row["slots"]:
        f = s["features"]
        x = [f[k] for k in FEATS] + [f["support"] ** 2, f["support"] * f["dist"]]
        if use_v:
            x += [s["verifier"][k] for k in VFEATS]
        out.append(x)
    return np.array(out, dtype=float)


def answer(row, probs, tau, switch, lexset):
    """One answer per crop: the slot with the highest keep-probability if >= tau (else abstain); a verifier choice of
    another listed name with p >= switch renames it."""
    j = int(np.argmax(probs))
    if probs[j] < tau:
        return None
    s = row["slots"][j]
    name = s["name"]
    v = s.get("verifier")
    if switch is not None and v and v["choice"] not in (None, NONE) and key(v["choice"]) in lexset and v["p_choice"] >= switch:
        name = v["choice"]
    return name


def metrics(rows, answers, lexset):
    n = len(rows)
    ans = [a for a in answers if a is not None]
    correct = sum(a is not None and key(a) == key(r["gold"]) for r, a in zip(rows, answers))
    wrong_listed = sum(a is not None and key(a) != key(r["gold"]) and key(a) in lexset for r, a in zip(rows, answers))
    p = correct / max(len(ans), 1)
    rec = correct / n
    return {"accuracy": rec, "precision": p, "answered": len(ans) / n, "f1": 2 * p * rec / max(p + rec, 1e-9),
            "wrong_drug_rate": wrong_listed / max(len(ans), 1)}


TAUS = [0.0] + list(np.arange(0.05, 0.95, 0.025))
SWITCHES = [None, 0.5, 0.6, 0.7, 0.8, 0.9]


def tune(rows, probs, lexset, use_switch, target):
    best = (-1, None)
    for t in TAUS:
        for w in (SWITCHES if use_switch else [None]):
            m = metrics(rows, [answer(r, p, t, w, lexset) for r, p in zip(rows, probs)], lexset)[target]
            if m > best[0]:
                best = (m, (t, w))
    return best[1]


def corr(rows):
    return np.array([[r["slots"][j]["label"] for j in range(len(r["slots"]))] for r in rows], dtype=object)


def keepdrop(val, test, use_v, lexset, target):
    Xv, Xt = [X_of(r, use_v) for r in val], [X_of(r, use_v) for r in test]
    yv = [np.array([s["label"] for s in r["slots"]], float) for r in val]
    folds = np.arange(len(val)) % 5
    np.random.default_rng(0).shuffle(folds)
    cv_ans = [None] * len(val)
    for f in range(5):
        tr = [i for i in range(len(val)) if folds[i] != f]
        m = fit(np.vstack([Xv[i] for i in tr]), np.concatenate([yv[i] for i in tr]))
        t, w = tune([val[i] for i in tr], [predict(m, Xv[i]) for i in tr], lexset, use_v, target)
        for i in range(len(val)):
            if folds[i] == f:
                cv_ans[i] = answer(val[i], predict(m, Xv[i]), t, w, lexset)
    m = fit(np.vstack(Xv), np.concatenate(yv))
    t, w = tune(val, [predict(m, x) for x in Xv], lexset, use_v, target)
    test_ans = [answer(r, predict(m, x), t, w, lexset) for r, x in zip(test, Xt)]
    return cv_ans, test_ans, {"tau": t, "switch": w}


def simple(rows, kind):
    out = []
    for r in rows:
        if kind == "greedy_raw":
            out.append(clean(r["greedy"]) or None)
        elif kind == "greedy_snap":
            g = next(s for s in r["slots"] if s["features"]["in_greedy"])
            out.append(g["name"] if g["snapped"] else (g["raw"] or None))
        else:  # vote: largest slot, ties to the greedy one
            s = max(r["slots"], key=lambda s: (s["features"]["support_n"], s["features"]["in_greedy"]))
            out.append(s["name"] if s["snapped"] else (s["raw"] or None))
    return out


def paired(rows, a, b, stat, lexset, B=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(rows)
    ca = np.array([x is not None and key(x) == key(r["gold"]) for r, x in zip(rows, a)], float)
    cb = np.array([x is not None and key(x) == key(r["gold"]) for r, x in zip(rows, b)], float)
    na = np.array([x is not None for x in a], float); nb = np.array([x is not None for x in b], float)
    wa = np.array([x is not None and key(x) != key(r["gold"]) and key(x) in lexset for r, x in zip(rows, a)], float)
    wb = np.array([x is not None and key(x) != key(r["gold"]) and key(x) in lexset for r, x in zip(rows, b)], float)

    def f(c, nn, w, idx):
        if stat == "accuracy":
            return c[idx].mean()
        if stat == "wrong_drug_rate":
            return w[idx].sum() / max(nn[idx].sum(), 1)
        p = c[idx].sum() / max(nn[idx].sum(), 1); r = c[idx].mean()
        return 2 * p * r / max(p + r, 1e-9)
    full = np.arange(n)
    d0 = f(ca, na, wa, full) - f(cb, nb, wb, full)
    ds = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        ds[i] = f(ca, na, wa, idx) - f(cb, nb, wb, idx)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return {"diff": float(d0), "ci": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))], "p": float(min(1, p))}


def cmd_decide(args) -> int:
    import bd_read
    lexset = {key(r["gold"]) for r in bd_read.records(LEX_SPLIT)}
    val, test = load(args.val), load(args.test)
    res = {"reader": args.name, "target": args.target, "systems": {}}
    answers = {}
    for kind in ("greedy_raw", "greedy_snap", "vote"):
        answers[kind] = (simple(val, kind), simple(test, kind), None)
    answers["keepdrop"] = keepdrop(val, test, False, lexset, args.target)
    for vname, (vval, vtest) in zip(args.verifier_names, zip(args.val_vt, args.test_vt)):
        answers[f"full_{vname}"] = keepdrop(load(Path(vval)), load(Path(vtest)), True, lexset, args.target)
    for k, (av, at, s) in answers.items():
        res["systems"][k] = {"val_cv": metrics(val, av, lexset), "test": metrics(test, at, lexset), "settings": s}
    # coverage: some slot names the gold
    res["slot_coverage"] = {"val": float(np.mean([any(s["label"] for s in r["slots"]) for r in val])),
                            "test": float(np.mean([any(s["label"] for s in r["slots"]) for r in test]))}
    res["paired_test"] = {}
    for k in answers:
        if k in ("greedy_snap", "greedy_raw"):
            continue
        for ref in ("greedy_snap", "vote"):
            if k == ref:
                continue
            res["paired_test"][f"{k}_vs_{ref}"] = {st: paired(test, answers[k][1], answers[ref][1], st, lexset)
                                                   for st in ("f1", "accuracy", "wrong_drug_rate")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=str))
    for k, v in res["systems"].items():
        print(f"{args.name:10s} {k:18s} val F1 {v['val_cv']['f1']:.3f} acc {v['val_cv']['accuracy']:.3f} | "
              f"TEST F1 {v['test']['f1']:.3f} acc {v['test']['accuracy']:.3f} P {v['test']['precision']:.3f} "
              f"ans {v['test']['answered']:.3f} wrong {v['test']['wrong_drug_rate']:.3f}")
    print("coverage", res["slot_coverage"])
    return 0


def cmd_gate(args) -> int:
    rows = load(args.val)
    acc = np.mean([key(clean(r["greedy"])) == key(r["gold"]) for r in rows])
    import bd_read
    lex = Lexicon([r["gold"] for r in bd_read.records(LEX_SPLIT)])
    snap = np.mean([(lambda c: bool(c) and key(c[0][0]) == key(r["gold"]))(lex.cands(clean(r["greedy"]))) for r in rows])
    out = {"val_greedy_raw_accuracy": float(acc), "val_greedy_nearest_entry_accuracy": float(snap), "crops": len(rows),
           "rule": "drop the dataset if raw greedy accuracy > 0.90", "drop": bool(acc > 0.90)}
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))
    return 0


def cmd_tune_threshold(args) -> int:
    """Snap threshold on val by vote accuracy (the list-matching grid, as search v2 is tuned on dev)."""
    import bd_read
    lex = Lexicon([r["gold"] for r in bd_read.records(LEX_SPLIT)])
    rows = load(args.val)
    lexset = {key(n) for n in lex.names}
    best = None
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        rr = [{**r, "slots": build_slots(r, lex, t)} for r in rows]
        m = metrics(rr, simple(rr, "vote"), lexset)
        print(t, {k: round(v, 4) for k, v in m.items()})
        if best is None or m["f1"] > best[1]:
            best = (t, m["f1"])
    print("best threshold", best[0])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slots"); s.add_argument("--readings", nargs="+", required=True); s.add_argument("--outputs", nargs="+", required=True)
    s.add_argument("--threshold", type=float, default=0.5); s.add_argument("--train-readings", type=Path)
    i = sub.add_parser("items"); i.add_argument("--slots", type=Path, required=True); i.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("merge"); m.add_argument("--slots", type=Path, required=True)
    m.add_argument("--verifier-outputs", type=Path, nargs="+", required=True); m.add_argument("--output", type=Path, required=True)
    g = sub.add_parser("gate"); g.add_argument("--val", type=Path, required=True); g.add_argument("--out", type=Path)
    t = sub.add_parser("tune-threshold"); t.add_argument("--val", type=Path, required=True)
    d = sub.add_parser("decide")
    d.add_argument("--name", required=True); d.add_argument("--val", type=Path, required=True); d.add_argument("--test", type=Path, required=True)
    d.add_argument("--val-vt", nargs="*", default=[]); d.add_argument("--test-vt", nargs="*", default=[])
    d.add_argument("--verifier-names", nargs="*", default=[]); d.add_argument("--target", default="f1", choices=["f1", "accuracy"])
    d.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return {"slots": cmd_slots, "items": cmd_items, "merge": cmd_merge, "gate": cmd_gate, "decide": cmd_decide,
            "tune-threshold": cmd_tune_threshold}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
