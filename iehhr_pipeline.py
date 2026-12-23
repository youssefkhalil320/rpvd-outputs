#!/usr/bin/env python3
"""Decision stage on IEHHR (same recipe as the prescription pipeline, entity words instead of drug names).

  slots   each of the 9 readings is parsed into entity words (line, word, category, person); each word is snapped to
          the gazetteer of its category (all TRAIN words of that category; normalised Levenshtein <= threshold, tuned on
          val). Words naming the same (line, category, snapped word, k-th occurrence in the reading) form a slot; its
          person is the majority person. Features as in the prescription slots (support, in_greedy, snapped, dist,
          margin, log gazetteer frequency, raw agreement, slots on the record) + category one-hot.
  items   verifier multiple-choice items per slot: the LINE image, the raw reading and its category; options = up to 6
          gazetteer candidates + the raw word, shuffled, + NONE; on train they carry the target (gold word on that line
          with that category, else NONE).
  merge   verifier probabilities into slots.
  decide  systems on val (5-fold CV by record) and test (one look each): greedy, greedy+snap, vote (support >= 5/9),
          keep/drop, full (+ verifier) for every verifier given. Paired bootstrap over records vs greedy+snap and vote.
Metrics from iehhr_data.score: IEHHR Track 1/2 (line-level alignment, harmonic mean of the precision- and
recall-side means is primary), exact entity F1, wrong-entity rate (emitted words that are a gazetteer entry of their
category but match no gold word exactly / emitted words).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import iehhr_data as D
from slot_decide import fit, predict

NONE = "NONE"


def load(p):
    return [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]


def low(s):
    return s.lower()


class Gazetteer:
    def __init__(self, records):
        self.freq = {c: Counter() for c in D.CATS}
        for r in records:
            for g in r["gold"]:
                self.freq[g["category"]][g["text"]] += 1
        self.words = {c: list(self.freq[c]) for c in D.CATS}
        self.keys = {c: [low(w) for w in self.words[c]] for c in D.CATS}
        self.cache = {}

    def cands(self, word, cat, limit=6):
        k = (word, cat)
        if k not in self.cache:
            self.cache[k] = [(self.words[cat][i], d) for _, d, i in
                             process.extract(low(word), self.keys[cat], scorer=Levenshtein.normalized_distance, limit=limit)]
        return self.cache[k]


def build_slots(row, gaz, threshold):
    readings = [row["greedy"]] + row["samples"]
    n = len(readings)
    groups = defaultdict(list)
    for ri, text in enumerate(readings):
        seen = Counter()
        for e in D.parse(text):
            c = gaz.cands(e["text"], e["category"])
            snapped = bool(c) and c[0][1] <= threshold
            word = c[0][0] if snapped else e["text"]
            base = (e["line"], e["category"], low(word))
            occ = seen[base]; seen[base] += 1
            groups[base + (occ,)].append((ri, e, c, snapped, word))
    slots = []
    for (line, cat, _, occ), items in groups.items():
        snapped = items[0][3]
        word = Counter(w for *_, w in items).most_common(1)[0][0]
        raw = Counter(e["text"] for _, e, *_ in items).most_common(1)[0][0]
        c = gaz.cands(raw, cat)
        person = Counter(e["person"] for _, e, *_ in items).most_common(1)[0][0]
        dist = float(np.mean([next((d for w, d in cc if low(w) == low(word)), 1.0) for _, _, cc, _, _ in items])) if snapped else 1.0
        pooled = {}
        for _, _, cc, _, _ in items:
            for w, d in cc:
                pooled[w] = min(d, pooled.get(w, 9))
        slots.append({"line": line, "category": cat, "text": word, "raw": raw, "person": person, "snapped": snapped,
                      "occ": occ, "candidates": [{"entry": w, "dist": d} for w, d in sorted(pooled.items(), key=lambda t: t[1])[:6]],
                      "features": {"support": len(items) / n, "support_n": len(items),
                                   "in_greedy": float(any(ri == 0 for ri, *_ in items)), "snapped": float(snapped),
                                   "dist": dist, "margin": (c[1][1] - c[0][1]) if len(c) > 1 else 1.0,
                                   "log_freq": math.log1p(gaz.freq[cat].get(word, 0)),
                                   "raw_agreement": Counter(low(e["text"]) for _, e, *_ in items).most_common(1)[0][1] / len(items),
                                   "page_slots": len(groups), "occ": occ,
                                   "person_agreement": Counter(e["person"] for _, e, *_ in items).most_common(1)[0][1] / len(items)}})
    return slots


def label_slots(slots, gold):
    """label = 1 if the slot's word matches (case-insensitive) an unused gold word with the same line and category."""
    used = set()
    for s in sorted(slots, key=lambda s: -s["features"]["support"]):
        s["label"] = 0
        for j, g in enumerate(gold):
            if j not in used and g["line"] == s["line"] and g["category"] == s["category"] and low(g["text"]) == low(s["text"]):
                used.add(j); s["label"] = 1; break


def cmd_slots(args):
    gaz = Gazetteer(D.split_records("train"))
    for src, split, dst in zip(args.readings, args.splits, args.outputs):
        recs = {r["key"]: r for r in D.split_records(split)}
        with open(dst, "w") as out:
            for row in load(src):
                rec = recs[row["key"]]
                row["slots"] = build_slots(row, gaz, args.threshold)
                label_slots(row["slots"], rec["gold"])
                row["lines"] = rec["lines"]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


def options(slot, key, i):
    names, seen = [], set()
    for w in [c["entry"] for c in slot["candidates"]] + [slot["raw"]]:
        if low(w) not in seen:
            seen.add(low(w)); names.append(w)
    random.Random(f"{key}:{i}").shuffle(names)
    return names + [NONE]


def cmd_items(args):
    recs = {r["key"]: r for r in D.split_records(args.split)}
    n = 0
    with open(args.output, "w") as out:
        for row in load(args.slots):
            gold = recs[row["key"]]["gold"]
            for i, s in enumerate(row["slots"]):
                if s["line"] >= len(row["lines"]):
                    continue
                opts = options(s, row["key"], i)
                golds = {low(g["text"]) for g in gold if g["line"] == s["line"] and g["category"] == s["category"]}
                tgt = next((j for j, o in enumerate(opts) if o != NONE and low(o) in golds), len(opts) - 1)
                out.write(json.dumps({"key": row["key"], "slot": i, "image": row["lines"][s["line"]],
                                      "raw": f'{s["raw"]}" (read as a {s["category"]} word', "options": opts, "target": tgt,
                                      "support_n": s["features"]["support_n"]}, ensure_ascii=False) + "\n")
                n += 1
    print(n, "items ->", args.output)
    return 0


def cmd_merge(args):
    ans = {}
    for p in args.verifier_outputs:
        for r in load(p):
            ans[(r["key"], r["slot"])] = r
    miss = 0
    with open(args.output, "w") as out:
        for row in load(args.slots):
            for i, s in enumerate(row["slots"]):
                r = ans.get((row["key"], i))
                if r is None:
                    miss += 1
                    s["verifier"] = {"choice": None, "p_choice": 0.0, "v_chosen": 0.0, "v_none": 0.0, "v_raw": 0.0}
                    continue
                p = dict(zip(r["options"], r["probs"]))
                ch = max(p, key=p.get)
                s["verifier"] = {"choice": ch, "p_choice": p[ch],
                                 "v_chosen": next((v for o, v in p.items() if o != NONE and low(o) == low(s["text"])), 0.0),
                                 "v_none": p.get(NONE, 0.0),
                                 "v_raw": next((v for o, v in p.items() if o != NONE and low(o) == low(s["raw"])), 0.0)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("merged,", miss, "missing ->", args.output)
    return 0


FEATS = ["support", "in_greedy", "snapped", "dist", "margin", "log_freq", "raw_agreement", "page_slots", "occ",
         "person_agreement"]
VFEATS = ["v_chosen", "v_none", "p_choice", "v_raw"]


def X_of(row, use_v):
    out = []
    for s in row["slots"]:
        f = s["features"]
        x = [f[k] for k in FEATS] + [f["support"] ** 2, f["support"] * f["dist"]] + [float(s["category"] == c) for c in D.CATS]
        if use_v:
            x += [s["verifier"][k] for k in VFEATS]
        out.append(x)
    return np.array(out, dtype=float).reshape(-1, len(FEATS) + 2 + len(D.CATS) + (len(VFEATS) if use_v else 0))


def emit(row, probs, tau, switch):
    out = []
    for s, p in zip(row["slots"], probs):
        if p < tau:
            continue
        text = s["text"]
        v = s.get("verifier")
        if switch is not None and v and v["choice"] not in (None, NONE) and v["p_choice"] >= switch:
            text = v["choice"]
        out.append({"line": s["line"], "text": text, "category": s["category"], "person": s["person"]})
    return out


TAUS = list(np.arange(0.05, 0.9, 0.025))
SWITCHES = [None, 0.5, 0.7, 0.9]


def f_of(rows, preds, recs):
    return D.score(preds, [recs[r["key"]] for r in rows])["track1"]["f"]


def tune(rows, probs, recs, use_v):
    best = (-1, None)
    for t in TAUS:
        for w in (SWITCHES if use_v else [None]):
            preds = {r["key"]: emit(r, p, t, w) for r, p in zip(rows, probs)}
            f = f_of(rows, preds, recs)
            if f > best[0]:
                best = (f, (t, w))
    return best[1]


def keepdrop(val, test, use_v, recs):
    Xv, Xt = [X_of(r, use_v) for r in val], [X_of(r, use_v) for r in test]
    yv = [np.array([s["label"] for s in r["slots"]], float) for r in val]
    folds = np.arange(len(val)) % 5
    np.random.default_rng(0).shuffle(folds)
    cv = {}
    for f in range(5):
        tr = [i for i in range(len(val)) if folds[i] != f and len(Xv[i])]
        m = fit(np.vstack([Xv[i] for i in tr]), np.concatenate([yv[i] for i in tr]))
        t, w = tune([val[i] for i in tr], [predict(m, Xv[i]) for i in tr], recs, use_v)
        for i in range(len(val)):
            if folds[i] == f:
                cv[val[i]["key"]] = emit(val[i], predict(m, Xv[i]) if len(Xv[i]) else [], t, w)
    idx = [i for i in range(len(val)) if len(Xv[i])]
    m = fit(np.vstack([Xv[i] for i in idx]), np.concatenate([yv[i] for i in idx]))
    t, w = tune(val, [predict(m, x) if len(x) else [] for x in Xv], recs, use_v)
    te = {r["key"]: emit(r, predict(m, x) if len(x) else [], t, w) for r, x in zip(test, Xt)}
    return cv, te, {"tau": t, "switch": w}


def simple(rows, kind, threshold_support=5):
    out = {}
    for r in rows:
        if kind == "greedy_raw":
            out[r["key"]] = D.parse(r["greedy"])
        else:
            keep = [s for s in r["slots"] if (s["features"]["in_greedy"] if kind == "greedy_snap" else s["features"]["support_n"] >= threshold_support)]
            out[r["key"]] = [{"line": s["line"], "text": s["text"], "category": s["category"], "person": s["person"]} for s in keep]
    return out


def wrong_entity(preds, rows, recs, gaz):
    em = wrong = 0
    for r in rows:
        gold = recs[r["key"]]["gold"]
        for p in preds.get(r["key"], []):
            em += 1
            in_gaz = gaz.freq[p["category"]].get(p["text"], 0) > 0
            hit = any(g["line"] == p["line"] and g["category"] == p["category"] and low(g["text"]) == low(p["text"]) for g in gold)
            wrong += in_gaz and not hit
    return wrong / max(em, 1)


def paired(rows, a, b, recs, B=10000, seed=42):
    """Record-level paired bootstrap of the Track-1 F (ratio of sums)."""
    per = []
    for r in rows:
        g = recs[r["key"]]["gold"]
        sa, pa, ga = D.score_record(a.get(r["key"], []), g, 1)
        sb, pb, gb = D.score_record(b.get(r["key"], []), g, 1)
        per.append((sa, pa, ga, sb, pb, gb))
    M = np.array(per)

    def F(idx, o):
        s, p, g = M[idx, o].sum(), M[idx, o + 1].sum(), M[idx, o + 2].sum()
        P, R = s / max(p, 1), s / max(g, 1)
        return 2 * P * R / max(P + R, 1e-9)
    full = np.arange(len(rows))
    d0 = F(full, 0) - F(full, 3)
    rng = np.random.default_rng(seed)
    ds = np.array([(lambda idx: F(idx, 0) - F(idx, 3))(rng.integers(0, len(rows), len(rows))) for _ in range(B)])
    return {"diff": float(d0), "ci": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))],
            "p": float(min(1, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))}


def cmd_decide(args):
    recs = {r["key"]: r for s in ("val", "test") for r in D.split_records(s)}
    gaz = Gazetteer(D.split_records("train"))
    val, test = load(args.val), load(args.test)
    systems = {k: (simple(val, k), simple(test, k), None) for k in ("greedy_raw", "greedy_snap", "vote")}
    systems["keepdrop"] = keepdrop(val, test, False, recs)
    for name, vv, vt in zip(args.verifier_names, args.val_vt, args.test_vt):
        systems[f"full_{name}"] = keepdrop(load(vv), load(vt), True, recs)
    res = {"reader": args.name, "systems": {}, "paired_test_track1": {}}
    vrecs, trecs = [recs[r["key"]] for r in val], [recs[r["key"]] for r in test]
    for k, (pv, pt, s) in systems.items():
        res["systems"][k] = {"val_cv": D.score(pv, vrecs), "test": D.score(pt, trecs), "settings": s,
                             "test_wrong_entity_rate": wrong_entity(pt, test, recs, gaz)}
        v, t = res["systems"][k]["val_cv"], res["systems"][k]["test"]
        print(f"{args.name:6s} {k:16s} val T1 {v['track1']['f']:.3f} | TEST T1 F {t['track1']['f']:.3f} "
              f"(R {t['track1']['recall_mean']:.3f} P {t['track1']['precision_mean']:.3f}) T2 F {t['track2']['f']:.3f} "
              f"exactF1 {t['exact_entity']['f1']:.3f} wrong {res['systems'][k]['test_wrong_entity_rate']:.3f}", flush=True)
    res["slot_coverage_test"] = float(np.mean([s["label"] for r in test for s in r["slots"]] or [0]))
    for k in systems:
        if k.startswith(("keepdrop", "full")):
            for ref in ("greedy_snap", "vote", "greedy_raw"):
                res["paired_test_track1"][f"{k}_vs_{ref}"] = paired(test, systems[k][1], systems[ref][1], recs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    for k, v in res["paired_test_track1"].items():
        print(k, f"{v['diff']*100:+.1f} [{v['ci'][0]*100:+.1f}, {v['ci'][1]*100:+.1f}] p={v['p']:.4f}")
    return 0


def cmd_tune_threshold(args):
    gaz = Gazetteer(D.split_records("train"))
    recs = {r["key"]: r for r in D.split_records("val")}
    rows = load(args.val)
    best = None
    for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        rr = [{**r, "slots": build_slots(r, gaz, t)} for r in rows]
        f = f_of(rr, simple(rr, "vote"), recs)
        print(t, round(f, 4), flush=True)
        if best is None or f > best[1]:
            best = (t, f)
    print("best threshold", best[0])
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slots"); s.add_argument("--readings", nargs="+"); s.add_argument("--splits", nargs="+")
    s.add_argument("--outputs", nargs="+"); s.add_argument("--threshold", type=float, default=0.3)
    i = sub.add_parser("items"); i.add_argument("--slots"); i.add_argument("--split"); i.add_argument("--output")
    m = sub.add_parser("merge"); m.add_argument("--slots"); m.add_argument("--verifier-outputs", nargs="+"); m.add_argument("--output")
    t = sub.add_parser("tune-threshold"); t.add_argument("--val")
    d = sub.add_parser("decide"); d.add_argument("--name"); d.add_argument("--val"); d.add_argument("--test")
    d.add_argument("--val-vt", nargs="*", default=[]); d.add_argument("--test-vt", nargs="*", default=[])
    d.add_argument("--verifier-names", nargs="*", default=[]); d.add_argument("--out")
    a = ap.parse_args()
    return {"slots": cmd_slots, "items": cmd_items, "merge": cmd_merge, "decide": cmd_decide,
            "tune-threshold": cmd_tune_threshold}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
