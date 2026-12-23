#!/usr/bin/env python3
"""Generalisation of why_astra.py: per gold drug, rival vs our system (cheap9 decide_vt) on test.
usage: why_rival.py NAME RIVAL_PER_MEDICATION_CSV [RIVAL_RAW_JSONL]
Writes outputs/closed_models/why_rival/NAME/{per_gold.jsonl,summary.json}."""
import json, re, sys
from pathlib import Path
import pandas as pd
from evaluate_real_fields_from_fulltext import name_key
import evaluate_real_fields_from_fulltext as ev
ev.NAME_MATCH = "canonical"
name, rcsv = sys.argv[1], sys.argv[2]
OUT = Path("outputs/closed_models/why_rival") / name; OUT.mkdir(parents=True, exist_ok=True)
K = lambda s: re.sub(r"_surya.*$", "", s)
A = pd.read_csv(rcsv); O = pd.read_csv("outputs/cheap9/decide_vt/test_eval/per_medication.csv")
lex = {name_key(l.strip()) for l in open("data/drug_lexicon_v3_train.txt") if l.strip()}
araw = {}
if len(sys.argv) > 3:
    for l in open(sys.argv[3]):
        r = json.loads(l); araw[K(r["key"])] = r
slots = {K(r["key"]): r for r in map(json.loads, open("outputs/cheap9/test_slots_vt.jsonl"))}
# train frequency of gold names
def gold_rows(df):
    g = df[df.gold_index.notna()].copy(); g["key"] = g.image_id.map(K); return g.set_index(["key", "gold_index"])
ga, go = gold_rows(A), gold_rows(O)
rows = []
for idx, ra in ga.iterrows():
    ro = go.loc[idx]; key, gi = idx; gk = name_key(ra.gold_medication_name)
    rec = {"key": key, "gold_index": gi, "gold": ra.gold_medication_name, "in_lexicon": gk in lex,
           "rival": ra.category, "rival_pred": ra.predicted_name_view, "rival_exact": bool(ra.name_exact),
           "ours": ro.category, "ours_pred": ro.predicted_name_view, "ours_exact": bool(ro.name_exact)}
    stage, ex = "never_read", []
    for s in slots.get(key, {"slots": []})["slots"]:
        raw = s.get("raw_lines", [])
        cand_hit = any(name_key(c["entry"]) == gk for c in s.get("candidates", [])) or name_key(s.get("name") or "") == gk
        raw_hit = any(gk and gk in name_key(x) for x in raw)
        if cand_hit or raw_hit:
            if cand_hit: stage = "candidate_present"
            elif stage == "never_read": stage = "raw_only"
            ex.append({"slot_name": s.get("name"), "raw": raw[:4], "verifier_choice": s.get("verifier", {}).get("choice"),
                       "support": s["features"]["support"]})
    rec["our_stage"], rec["slot_examples"] = stage, ex
    rec["rival_raw_lines"] = araw.get(key, {}).get("full_text")
    rows.append(rec)
df = pd.DataFrame(rows)
# join train frequency bucket computed by the Astra run
pa = pd.read_json("outputs/closed_models/why_astra/per_gold.jsonl", lines=True)
if "bucket" in pa:
    df = df.merge(pa[["key", "gold_index", "bucket"]], on=["key", "gold_index"], how="left")
df.to_json(OUT / "per_gold.jsonl", orient="records", lines=True, force_ascii=False)
ro_ = df[df.rival_exact & ~df.ours_exact]; oo = df[~df.rival_exact & df.ours_exact]
def loss_cause(r):
    if r.our_stage != "candidate_present": return r.our_stage
    ch = [e["verifier_choice"] for e in r.slot_examples]
    if any(c is not None and name_key(str(c)) == name_key(r.gold) for c in ch):
        return "verifier_right_dropped" if r.ours == "OM" else "verifier_right_other"
    if any(c in (None, "NONE", "none") for c in ch): return "verifier_none"
    return "verifier_other_drug"
ro_ = ro_.assign(cause=ro_.apply(loss_cause, axis=1))
summ = {"gold": len(df), "both": int((df.rival_exact & df.ours_exact).sum()), "rival_only": len(ro_), "ours_only": len(oo),
        "neither": int((~df.rival_exact & ~df.ours_exact).sum()),
        "rival_recall": round(100 * df.rival_exact.mean(), 1), "ours_recall": round(100 * df.ours_exact.mean(), 1),
        "rival_only_cause": ro_.cause.value_counts().to_dict(),
        "rival_only_our_category": ro_.ours.value_counts().to_dict(),
        "ours_only_rival_category": oo.rival.value_counts().to_dict(),
        "by_lexicon": {str(k): [len(g), round(100 * g.rival_exact.mean(), 1), round(100 * g.ours_exact.mean(), 1)] for k, g in df.groupby("in_lexicon")}}
if "bucket" in df:
    summ["by_train_freq"] = {str(k): [len(g), round(100 * g.rival_exact.mean(), 1), round(100 * g.ours_exact.mean(), 1)] for k, g in df.groupby("bucket")}
# predicted-line accounting (precision side)
for nm, d in (("rival", A), ("ours", O)):
    p = d[d.predicted_name_view.notna()] if "predicted_name_view" in d else d
    summ[f"{nm}_pred_lines"] = int(len(p)); summ[f"{nm}_categories"] = d.category.value_counts().to_dict()
(OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))
