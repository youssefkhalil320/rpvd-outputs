#!/usr/bin/env python3
"""Step 16 workload accounting for the assistant operating point of section 9 (test, paper-only).
Auto-accept: an output line whose slot's verifier top probability >= the E5 'verifier' alpha=0.10 threshold
(chosen on dev). Deferred items: every other slot whose conformal candidate set (verifier options with
p >= 1 - q, q from outputs/paper/e5/main8b/risk_control.json) is non-empty. Each gold line is then
A) covered by a correct auto-accepted line, B) offered in some deferred candidate set, or C) offered nowhere.
Writes outputs/final_gaps/workload.json."""
import json, glob
from pathlib import Path
import numpy as np
from risk_control import build_lines
from rl_reward import _golds
from evaluate_real_fields_from_fulltext import name_key, best_pred_view
from slot_vote import _match

E = json.load(open("outputs/paper/e5/main8b/e5.json"))
th = E["selectors"]["verifier"]["operating_points"]["0.1"]["threshold"]
q = json.load(open("outputs/paper/e5/main8b/risk_control.json"))["candidate_sets"]["q"]
dev, test, _, lines, ann, tau, switch = build_lines(Path("outputs/cheap9/dev_slots_vt.jsonl"), Path("outputs/cheap9/test_slots_vt.jsonl"))
V = {(r["key"], r["slot"]): r for f in glob.glob("outputs/cheap9/verifier/test_s*.jsonl") for r in map(json.loads, open(f))}
lex = {name_key(l.strip()) for l in open("data/drug_lexicon_v3_train.txt") if l.strip()}
byk = {p["key"]: p for p in test}
for r in lines: r["v_top"] = float(byk[r["key"]]["slots"][r["slot"]]["verifier"]["v_top"])
auto = [r for r in lines if r["v_top"] >= th]
autoslots = {(r["key"], r["slot"]) for r in auto}
c = dict(pages=len(test), gold=0, A=0, B=0, C=0, C_unlisted=0, auto_lines=len(auto), auto_wrong=sum(not r["correct"] for r in auto),
         auto_wrong_real=sum(r["wrong_real"] for r in auto), deferred_items=0, deferred_items_with_gold=0, set_sizes=[],
         output_lines=len(lines))
c.update(names_to_review=0, names_with_gold=0, B_outputonly=0, outputonly_items=0, outputonly_sizes=0)
outslots = {(r["key"], r["slot"]) for r in lines}
for page in test:
    k = page["key"]; golds = _golds(ann[k].get("medications") or [])
    pl = [r for r in lines if r["key"] == k and r["v_top"] >= th]
    pairs, _, _ = _match(golds, [r["text"] for r in pl])
    A = {g.index for g, p, kind in pairs if kind == "EXACT" and pl[p.index]["correct"]}
    offered, names, offered_o = set(), set(), set()
    autonames = {name_key(r["text"].split()[0]) for r in pl}
    for i, s in enumerate(page["slots"]):
        if (k, i) in autoslots: continue
        v = V[(k, i)]; cand = [o for o, pr in zip(v["options"][:-1], v["probs"][:-1]) if pr >= 1 - q]
        if not cand: continue
        c["deferred_items"] += 1; c["set_sizes"].append(len(cand))
        ck = {name_key(o) for o in cand}
        hit = {g.index for g in golds if name_key(g.medication_name) in ck}
        c["deferred_items_with_gold"] += bool(hit); offered |= hit; names |= ck
        if (k, i) in outslots:
            c["outputonly_items"] += 1; c["outputonly_sizes"] += len(cand); offered_o |= hit; c["outputonly_items_with_gold"] = c.get("outputonly_items_with_gold", 0) + bool(hit)
    names -= {name_key(g_.medication_name) for g_ in golds if g_.index in A}
    c["names_to_review"] += len(names); c["names_with_gold"] += len(names & {name_key(g.medication_name) for g in golds})
    c["B_outputonly"] += len([g for g in golds if g.index not in A and g.index in offered_o])
    for g in golds:
        c["gold"] += 1
        if g.index in A: c["A"] += 1
        elif g.index in offered: c["B"] += 1
        else:
            c["C"] += 1; c["C_unlisted"] += name_key(g.medication_name) not in lex
s = c.pop("set_sizes"); c["mean_set_size"] = float(np.mean(s)); c["threshold"] = th; c["q"] = q
per100 = {k: round(100 * v / c["pages"], 1) for k, v in c.items() if isinstance(v, int) and k != "pages"}
json.dump({"counts": c, "per_100_pages": per100}, open("outputs/final_gaps/workload.json", "w"), indent=1)
print(json.dumps(c, indent=1)); print(json.dumps(per100, indent=1))
