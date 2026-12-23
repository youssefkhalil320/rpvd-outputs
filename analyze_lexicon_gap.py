#!/usr/bin/env python3
"""Why gold drug names are missing from the search list (data/drug_lexicon_v2_train.txt).

Every dev/test gold mention whose canonical name key is not a list key is assigned the first matching cause:
  known_from_train      the same canonical name occurs in TRAIN gold (could be listed without leakage)
  lost_in_list_building a raw source (eg-drugs product names, catalog products, ingredients) contains it
                        but our brand-part normalisation cut it
  list_has_prefix       a list entry equals the gold name's first 1-2 words (gold adds descriptor words)
  gold_is_prefix        the gold name is the first word(s) of a list entry (list adds e.g. PLUS / FORTE)
  near_entry_typo_like  a list entry within edit distance <= 2 (or <= 20% of length)
  not_found             none of the above
The earlier per-name review verdict (outputs/lexicon_coverage/review/drug_name_review.csv) is attached.
"""
import csv, json, re, collections
from pathlib import Path
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
import evaluate_real_fields_from_fulltext as ev
ev.NAME_MATCH = "canonical"
from evaluate_real_fields_from_fulltext import name_key, norm
from build_drug_lexicon import brand_part

lexicon = [l.strip() for l in open("data/drug_lexicon_v2_train.txt") if l.strip()]
lex_keys = {name_key(e): e for e in lexicon}
lex_words = {}
for e in lexicon:
    w = e.split()
    for k in (1, 2):
        if len(w) >= k: lex_words.setdefault(name_key(" ".join(w[:k])), e)
raw_sources = [norm(n) for n in pd.read_csv("data/external/eg-drugs/eg_drugs.csv")["name"].dropna()]
cat = json.load(open("data/external/medicine-search/catalog.json"))
for r in cat.get("records") or cat.get("data") or []:
    if isinstance(r, dict):
        raw_sources += [norm(r.get("n")), norm(r.get("b"))]
raw_keys = set()
for s in raw_sources:
    w = s.split()
    for k in range(1, min(5, len(w)) + 1): raw_keys.add(name_key(" ".join(w[:k])))
review = {}
for row in csv.DictReader(open("outputs/lexicon_coverage/review/drug_name_review.csv")):
    review[name_key(row["gold_name"])] = row
split = json.load(open("normalized_gold_v1/real_train_dev_test_split_v2.json"))
where = {k: sp for sp in ("train", "dev", "test") for k in split[sp]}
ann = json.load(open("normalized_gold_v1/merged_normalized_gold_annotations.json"))
train_names = collections.Counter()
for a in ann:
    if where.get(Path(a["image_filename"]).stem) == "train":
        for m in a.get("medications") or []:
            if m.get("medication_name"): train_names[name_key(m["medication_name"])] += 1
rows = []
for a in ann:
    sp = where.get(Path(a["image_filename"]).stem)
    if sp not in ("dev", "test"): continue
    for m in a.get("medications") or []:
        g = m.get("medication_name")
        if not g: continue
        k = name_key(g)
        if k in lex_keys: rows.append({"split": sp, "gold": g, "in_list": True}); continue
        words = norm(g).split()
        near = process.extractOne(k, list(lex_keys), scorer=Levenshtein.distance)
        if train_names[k]: cause = "known_from_train"
        elif k in raw_keys: cause = "lost_in_list_building"
        elif any(name_key(" ".join(words[:j])) in lex_keys for j in (1, 2) if len(words) > j): cause = "list_has_prefix"
        elif k in lex_words: cause = "gold_is_prefix"
        elif near and (near[1] <= 2 or near[1] <= 0.2 * len(k)): cause = "near_entry_typo_like"
        else: cause = "not_found"
        r = review.get(k, {})
        rows.append({"split": sp, "gold": g, "in_list": False, "cause": cause, "train_mentions": train_names[k],
                     "nearest": lex_keys[near[0]] if near else "", "nearest_dist": near[1] if near else None,
                     "review_category": r.get("category", "not_reviewed"), "review_intended": r.get("intended_name", ""),
                     "review_evidence": r.get("evidence_type", "")})
out = Path("outputs/lexicon_gap"); out.mkdir(exist_ok=True, parents=True)
with open(out / "missing_mentions.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=["split", "gold", "in_list", "cause", "train_mentions", "nearest", "nearest_dist", "review_category", "review_intended", "review_evidence"])
    w.writeheader(); w.writerows(rows)
for sp in ("dev", "test"):
    R = [r for r in rows if r["split"] == sp]; M = [r for r in R if not r["in_list"]]
    print(f"\n{sp}: {len(R)} gold mentions, not in list {len(M)} ({100*len(M)/len(R):.1f}%)")
    for c, n in collections.Counter(r["cause"] for r in M).most_common():
        print(f"   {c:24s} {n:4d} ({100*n/len(M):4.1f}% of missing)")
    print("   review verdicts of missing:", dict(collections.Counter(r["review_category"] for r in M).most_common()))
