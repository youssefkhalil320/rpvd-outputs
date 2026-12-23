#!/usr/bin/env python3
"""Why does GPT-6.2 Astra (zero-shot + search v2) beat our system (cheap9 decide_vt) on test?
Per gold drug: who gets it exactly; for the drugs only Astra gets, where our pipeline lost it.
Writes outputs/closed_models/why_astra/{per_gold.csv,summary.json}."""
import json, re
from collections import Counter
from pathlib import Path
import pandas as pd
from evaluate_real_fields_from_fulltext import name_key
import evaluate_real_fields_from_fulltext as ev
ev.NAME_MATCH = "canonical"

OUT = Path("outputs/closed_models/why_astra")
A = pd.read_csv("outputs/fair_compare/closed_gpt-6.2-astra/test_search_eval/per_medication.csv")
O = pd.read_csv("outputs/cheap9/decide_vt/test_eval/per_medication.csv")
lex = {name_key(l.strip()) for l in open("data/drug_lexicon_v3_train.txt") if l.strip()}
araw = {}
for l in open("outputs/closed_models/main/gpt-6.2-astra_test_final.jsonl"):
    r = json.loads(l); araw[re.sub(r"_surya.*$", "", r["key"])] = r
slots = {}
for l in open("outputs/cheap9/test_slots_vt.jsonl"):
    r = json.loads(l); slots[re.sub(r"_surya.*$", "", r["key"])] = r

def gold_rows(df):
    g = df[df.gold_index.notna()].copy()
    g["key"] = g.image_id.str.replace(r"_surya.*$", "", regex=True)
    return g.set_index(["key", "gold_index"])

ga, go = gold_rows(A), gold_rows(O)
rows = []
for idx, ra in ga.iterrows():
    ro = go.loc[idx]
    key, gi = idx
    gold = ra.gold_medication_name; gk = name_key(gold)
    rec = {"key": key, "gold_index": gi, "gold": gold, "in_lexicon": gk in lex,
           "astra": ra.category, "astra_pred": ra.predicted_name_view, "astra_exact": bool(ra.name_exact),
           "ours": ro.category, "ours_pred": ro.predicted_name_view, "ours_exact": bool(ro.name_exact),
           "page_gold": len(slots[key]["gold_medications"]) if key in slots else None,
           "page_slots": len(slots[key]["slots"]) if key in slots else None}
    # where in our pipeline is the gold name?
    stage = "never_read"
    for s in slots.get(key, {"slots": []})["slots"]:
        cand = [c["entry"] for c in s.get("candidates", [])]
        raw_names = [ln for ln in s.get("raw_lines", [])]
        raw_hit = any(gk and gk in name_key(x) for x in raw_names)
        cand_hit = any(name_key(c) == gk for c in cand) or name_key(s.get("name") or "") == gk
        if cand_hit:
            v = s.get("verifier", {})
            stage = "candidate_present" if stage in ("never_read", "raw_only") else stage
            rec.setdefault("slot_examples", []).append({"slot_name": s.get("name"), "raw": raw_names[:4],
                                                        "verifier_choice": v.get("choice"), "support": s["features"]["support"]})
        elif raw_hit and stage == "never_read":
            stage = "raw_only"
            rec.setdefault("slot_examples", []).append({"slot_name": s.get("name"), "raw": raw_names[:4],
                                                        "verifier_choice": s.get("verifier", {}).get("choice"), "support": s["features"]["support"]})
    rec["our_stage"] = stage
    rec["astra_raw_lines"] = araw.get(key, {}).get("full_text")
    rows.append(rec)
df = pd.DataFrame(rows)
df.to_json(OUT / "per_gold.jsonl", orient="records", lines=True, force_ascii=False)
both = (df.astra_exact & df.ours_exact).sum(); a_only = (df.astra_exact & ~df.ours_exact).sum()
o_only = (~df.astra_exact & df.ours_exact).sum(); neither = (~df.astra_exact & ~df.ours_exact).sum()
ao = df[df.astra_exact & ~df.ours_exact]
summ = {"gold": len(df), "both": int(both), "astra_only": int(a_only), "ours_only": int(o_only), "neither": int(neither),
        "astra_only_by_our_category": ao.ours.value_counts().to_dict(),
        "astra_only_by_our_stage": ao.our_stage.value_counts().to_dict(),
        "astra_only_by_category_stage": ao.groupby(["ours", "our_stage"]).size().to_dict(),
        "recall_by_lexicon": {str(k): {"n": int(len(g)), "astra": round(100 * g.astra_exact.mean(), 1), "ours": round(100 * g.ours_exact.mean(), 1)}
                              for k, g in df.groupby("in_lexicon")},
        "recall_by_page_size": {k: {"n": int(len(g)), "astra": round(100 * g.astra_exact.mean(), 1), "ours": round(100 * g.ours_exact.mean(), 1)}
                                for k, g in df.groupby(pd.cut(df.page_gold, [0, 2, 4, 6, 100], labels=["1-2", "3-4", "5-6", "7+"]), observed=True)}}
summ["astra_only_by_category_stage"] = {f"{a}|{b}": int(v) for (a, b), v in summ["astra_only_by_category_stage"].items()}
(OUT / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
