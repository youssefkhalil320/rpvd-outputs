#!/usr/bin/env python3
"""Error analysis of the best system (cheap9: 8B reader x 9 readings -> slots (list v3) -> trained 8B verifier
-> logistic keep/drop). Dev uses the out-of-fold predictions of slot_decide's 5-fold CV (the numbers fixes
should be chosen on); test uses the dev-refit model (descriptive only, reproduces the reported 61.0).

Every gold drug gets one loss stage, in pipeline order:
  exact                  final output names it exactly
  never_read             no raw line in any of the 9 readings is within CER 0.6 of the gold name
  far_misread            best raw line CER in (0.3, 0.6], gold is not a candidate of any slot
  not_in_list            read close (CER <= 0.3) but the gold name is not in the search list, not a candidate
  search_miss            read close, gold in the list, but not among any slot's candidates
  candidate_not_chosen   gold is a slot candidate but the slot's name is another entry and the verifier did
                         not switch to it (sub-reason: verifier NONE / other drug / gold below switch threshold)
  right_slot_dropped     a slot names the gold drug (after switching) but the classifier dropped it (p < tau)
  lost_after_keep        a kept slot names the gold drug but it was deduplicated away / matched elsewhere
Each predicted line that is not EXACT is classified too (wrong name for a real gold line, duplicate, insertion).
Oracle ceilings on dev: perfect keep/drop, + perfect naming among candidates.
Writes outputs/error_analysis/cheap9_{dev,test}/{per_drug.csv,extra_lines.csv,summary.json}.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import evaluate_real_fields_from_fulltext as ev
from evaluate_real_fields_from_fulltext import best_pred_view, name_key, safe_cer
from rl_reward import _golds, _match
from slot_decide import choose, features, fit, page_lines, predict
from slot_vote import Slot, finalize

ev.NAME_MATCH = "canonical"
R = Path("outputs/cheap9")
OUT = Path("outputs/error_analysis")
load = lambda p: [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]
stem = lambda f: Path(f).stem
ann1 = {stem(a["image_filename"]): a for a in json.loads(Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
split = json.loads(Path("normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
lex = {name_key(l.strip()) for l in open("data/drug_lexicon_v3_train.txt") if l.strip()}
base_key = lambda k: re.sub(r"_surya.*$", "", k)
train_freq = Counter()
by_base = {base_key(k): v for k, v in ann1.items()}
for k in split["train"]:
    a = by_base.get(base_key(k)) or ann1.get(k)
    for m in (a or {}).get("medications") or []:
        if m.get("medication_name"):
            train_freq[name_key(str(m["medication_name"]))] += 1


def bucket(n):
    return "unseen" if n == 0 else "1-2x" if n <= 2 else "3-9x" if n <= 9 else "10x+"


def run_decide():
    dev, test = load(R / "dev_slots_vt.jsonl"), load(R / "test_slots_vt.jsonl")
    width = len(features(dev[0]["slots"][0], True))
    X = [np.array([features(s, True) for s in p["slots"]]).reshape(-1, width) for p in dev]
    y = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in dev]
    folds = np.arange(len(dev)) % 5
    np.random.default_rng(0).shuffle(folds)
    dec = {}
    for f in range(5):
        tr = [i for i in range(len(dev)) if folds[i] != f]
        model = fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        tau, switch, _ = choose([dev[i] for i in tr], [predict(model, X[i]) for i in tr], ann1, True)
        for i in range(len(dev)):
            if folds[i] == f:
                dec[dev[i]["key"]] = (predict(model, X[i]), tau, switch)
    model = fit(np.vstack(X), np.concatenate(y))
    tau, switch, _ = choose(dev, [predict(model, x) for x in X], ann1, True)
    for p in test:
        dec[p["key"]] = (predict(model, np.array([features(s, True) for s in p["slots"]]).reshape(-1, width)), tau, switch)
    return dev, test, dec


def slot_final_name(s, switch):
    v = s.get("verifier") or {}
    if switch is not None and v.get("choice") not in (None, "NONE") and v["p_choice"] >= switch:
        return v["choice"], True
    return s["name"], False


def raw_lines(page):
    out = []
    for s in page["slots"]:
        out += s.get("raw_lines", [])
    # raw_answers holds every reading's lines (incl. ones that never formed a slot)
    for ans in page.get("raw_answers") or []:
        out += [x for x in (ans or []) if isinstance(x, str)]
    return out


def analyse(pages, dec, split_name):
    drugs, extras = [], []
    tot = Counter()
    for page in pages:
        key = page["key"]
        probs, tau, switch = dec[key]
        golds = _golds(ann1[key].get("medications") or [])
        lines = page_lines(page, probs, tau, switch)
        pairs, oms, ins = _match(golds, lines)
        tot["tp"] += sum(k == "EXACT" for _, _, k in pairs); tot["pred"] += len(lines); tot["gold"] += len(golds)
        out_of = {}
        for g, p, k in pairs:
            out_of[g.index] = (k, lines[p.index] if hasattr(p, "index") else str(p))
        rl = raw_lines(page)
        slot_info = []
        for s, pr in zip(page["slots"], probs):
            nm, switched = slot_final_name(s, switch)
            slot_info.append({"slot": s, "p": float(pr), "kept": pr >= tau, "final": nm, "switched": switched,
                              "cands": {name_key(c["entry"]) for c in s.get("candidates", [])}})
        n_lines, n_gold = len(lines), len(golds)
        for g in golds:
            gk = name_key(g.medication_name)
            kind, line = out_of.get(g.index, ("OM", None))
            best_cer = min((safe_cer(gk, name_key(best_pred_view(x, g.medication_name))) for x in rl), default=9.0)
            raw_exact = any(name_key(best_pred_view(x, g.medication_name)) == gk for x in rl)
            naming = [si for si in slot_info if name_key(si["final"]) == gk]
            cand = [si for si in slot_info if gk in si["cands"] or name_key(si["slot"]["name"]) == gk]
            sub = ""
            if kind == "EXACT":
                stage = "exact"
            elif naming and any(si["kept"] for si in naming):
                stage = "lost_after_keep"
            elif naming:
                stage = "right_slot_dropped"
                si = max(naming, key=lambda z: z["p"])
                sub = f"p={si['p']:.2f}/tau={tau:.2f}"
            elif cand:
                stage = "candidate_not_chosen"
                si = max(cand, key=lambda z: z["slot"]["features"]["support"])
                v = si["slot"].get("verifier") or {}
                ch = v.get("choice")
                sub = ("verifier_none" if ch in (None, "NONE") else
                       "verifier_right_below_switch" if name_key(ch) == gk else "verifier_other_drug")
            elif best_cer > 0.6:
                stage = "never_read"
            elif best_cer > 0.3:
                stage = "far_misread"
            elif gk not in lex:
                stage = "not_in_list"
            else:
                stage = "search_miss"
            support = max((si["slot"]["features"]["support"] for si in (naming or cand)), default=0.0)
            drugs.append({"split": split_name, "key": key, "gold_index": g.index, "gold": g.medication_name, "outcome": kind,
                          "stage": stage, "sub": sub, "pred_line": line, "best_raw_cer": round(best_cer, 3),
                          "raw_exact_somewhere": raw_exact, "in_list": gk in lex, "train_freq": train_freq[gk],
                          "bucket": bucket(train_freq[gk]), "support": round(support, 3), "redacted": "surya" in page["image_filename"],
                          "source": "photo_upload" if key.startswith("photo") else "app_upload",
                          "page_gold": n_gold, "page_lines": n_lines, "name_len": len(gk)})
        # predicted lines that are not EXACT
        used = {p.index: (g, k) for g, p, k in pairs}
        for i, line in enumerate(lines):
            g, k = used.get(i, (None, "INS"))
            if k == "EXACT":
                continue
            si = next((z for z in slot_info if z["kept"] and line.startswith(z["final"])), None)
            lk = name_key(line.split()[0]) if line.split() else ""
            dup = k == "INS" and any(name_key(best_pred_view(line, gg.medication_name)) == name_key(gg.medication_name) for gg in golds)
            extras.append({"split": split_name, "key": key, "line": line, "kind": "FUZZY" if k != "INS" else "INS",
                           "gold": g.medication_name if g else None, "duplicate_of_gold": dup,
                           "support": round(si["slot"]["features"]["support"], 3) if si else None,
                           "p": round(si["p"], 3) if si else None,
                           "real_drug": any(name_key(line).startswith(x) for x in [name_key(si["final"])] if si) and name_key(si["final"]) in lex if si else False,
                           "verifier_none": ((si["slot"].get("verifier") or {}).get("choice") in (None, "NONE")) if si else None})
    f1 = 2 * tot["tp"] / (tot["pred"] + tot["gold"])
    return drugs, extras, {"f1": round(100 * f1, 2), "precision": round(100 * tot["tp"] / tot["pred"], 2),
                           "recall": round(100 * tot["tp"] / tot["gold"], 2), "pred_lines": tot["pred"], "gold": tot["gold"],
                           "tp": tot["tp"]}


def oracles(pages):
    """Dev ceilings: perfect keep/drop over existing slots; + perfect naming among each slot's candidates."""
    res = {}
    for mode in ("keep", "keep+name"):
        tp = p = g = 0
        for page in pages:
            golds = _golds(ann1[page["key"]].get("medications") or [])
            gks = {name_key(x.medication_name): x.medication_name for x in golds}
            slots, keep = [], []
            for s in page["slots"]:
                name, text = s["name"], s["text"]
                if mode == "keep+name" and name_key(name) not in gks:
                    hit = next((c["entry"] for c in s.get("candidates", []) if name_key(c["entry"]) in gks), None)
                    if hit:
                        text, name = hit, hit
                lab = any(name_key(best_pred_view(text, x.medication_name)) == name_key(x.medication_name) for x in golds)
                slots.append(Slot(name=name, text=text, features=s["features"])); keep.append(lab)
            lines = finalize(slots, keep)
            pairs, _, _ = _match(golds, lines)
            tp += sum(k == "EXACT" for _, _, k in pairs); p += len(lines); g += len(golds)
        res[mode] = {"f1": round(100 * 2 * tp / (p + g), 2), "precision": round(100 * tp / max(p, 1), 2), "recall": round(100 * tp / g, 2)}
    return res


def table(rows, by, cols=("n", "recall")):
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r[by]].append(r)
    for k, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        out[str(k)] = {"n": len(rs), "recall": round(100 * sum(r["outcome"] == "EXACT" for r in rs) / len(rs), 1),
                       "stages": dict(Counter(r["stage"] for r in rs if r["stage"] != "exact").most_common())}
    return out


def main():
    dev, test, dec = run_decide()
    for name, pages in (("dev", dev), ("test", test)):
        drugs, extras, score = analyse(pages, dec, name)
        od = OUT / f"cheap9_{name}"; od.mkdir(parents=True, exist_ok=True)
        for fn, rows in (("per_drug.csv", drugs), ("extra_lines.csv", extras)):
            with (od / fn).open("w", newline="") as h:
                w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        n = len(drugs)
        stages = Counter(r["stage"] for r in drugs)
        summ = {"score": score,
                "stages_pct_of_gold": {k: [v, round(100 * v / n, 1)] for k, v in stages.most_common()},
                # F1 if every drug of this stage became exact with no new lines (FUZZY lines become TP; OM adds a line)
                "f1_ceiling_if_fixed": {},
                "candidate_not_chosen_sub": dict(Counter(r["sub"] for r in drugs if r["stage"] == "candidate_not_chosen")),
                "outcome_by_stage": {s: dict(Counter(r["outcome"] for r in drugs if r["stage"] == s)) for s in stages},
                "support_of_dropped": dict(Counter(round(r["support"] * 9) for r in drugs if r["stage"] == "right_slot_dropped")),
                "by_bucket": table(drugs, "bucket"), "by_in_list": table(drugs, "in_list"), "by_redacted": table(drugs, "redacted"),
                "by_source": table(drugs, "source"),
                "by_page_size": table([dict(r, ps="1-2" if r["page_gold"] <= 2 else "3-4" if r["page_gold"] <= 4 else "5-6" if r["page_gold"] <= 6 else "7+") for r in drugs], "ps"),
                "extra_lines": {"total": len(extras), "kinds": dict(Counter(e["kind"] for e in extras)),
                                "ins_duplicate_of_gold": sum(e["duplicate_of_gold"] for e in extras),
                                "ins_support_ge_7of9": sum(e["kind"] == "INS" and (e["support"] or 0) >= 7 / 9 - 1e-6 for e in extras),
                                "ins_real_list_drug": sum(e["kind"] == "INS" and bool(e["real_drug"]) for e in extras)}}
        tp, pr, g = score["tp"], score["pred_lines"], score["gold"]
        for s, c in stages.items():
            if s == "exact":
                continue
            fz = sum(1 for r in drugs if r["stage"] == s and r["outcome"] == "FUZZY")
            om = c - fz
            summ["f1_ceiling_if_fixed"][s] = round(100 * 2 * (tp + c) / (pr + om + g), 1)
        if name == "dev":
            summ["oracles"] = oracles(dev)
        (od / "summary.json").write_text(json.dumps(summ, indent=1))
        print(f"===== {name}\n" + json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
