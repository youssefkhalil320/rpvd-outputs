#!/usr/bin/env python3
"""Numbers for the paper from saved outputs (outputs/final_gaps): bootstrap CIs, paired size comparison, breakdowns,
Astra + stage risk-coverage / workload. Page bootstrap, 10,000 resamples, seed 42; original gold."""
import csv, glob, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process
import evaluate_real_fields_from_fulltext as ev
from evaluate_real_fields_from_fulltext import name_key, norm
from wrongdrug_paired import page_counts
ev.NAME_MATCH = "canonical"
O = Path("outputs/final_gaps"); O.mkdir(exist_ok=True)
DK = {l.replace(" ", "") for l in (norm(x) for x in Path("data/drug_lexicon_v2_external.txt").read_text().splitlines()) if l}
S2 = json.load(open("normalized_gold_v1/real_train_dev_test_split_v2.json")); TEST = sorted(S2["test"])
IDX = np.random.default_rng(42).integers(0, 700, (10000, 700))
P, FC, GP = "outputs/paper/pipeline/", "outputs/fair_compare/", "outputs/generality/pipeline/"

def table(path):
    df = pd.read_csv(path); paired = df["category"].isin(["EXACT", "FUZZY"])
    df["tp"] = df["name_exact"].astype(str) == "True"; df["gold"] = df["category"] != "INS"; df["pred"] = paired | (df["category"] == "INS")
    t = df.groupby("image_id")[["tp", "gold", "pred"]].sum().reindex(TEST, fill_value=0).values.astype(float)
    w = page_counts(Path(path), DK)
    return np.column_stack([t, [w.get(k, (0, 0))[0] for k in TEST]])
def stats(M):  # tp gold pred wrong, summed on the last-but-one axis
    tp, g, p, w = (M[..., i].sum(-1) for i in range(4)); 
    return 200 * tp / np.maximum(p + g, 1), 100 * w / np.maximum(p, 1)

paths = {}
for p in sorted(glob.glob(FC + "*/test_search_eval/per_medication.csv")): paths[p.split("/")[-3] + " | search"] = p
for p in sorted(glob.glob(FC + "*/test_raw_eval/per_medication.csv")): paths[p.split("/")[-3] + " | raw"] = p
for root in (GP, P):
    for p in sorted(glob.glob(root + "*/*/test_eval/per_medication.csv")): paths[p.split("/")[-4] + " | " + p.split("/")[-3]] = p
paths["cheap9 (main) | decide_vt"] = "outputs/cheap9/decide_vt/test_eval/per_medication.csv"
for d in ("decide_vt_test", "vote", "decide_noverifier"):
    f = f"outputs/safety/astra_verifier/{d}/test_eval/per_medication.csv"
    if Path(f).exists(): paths["astra k=1 | " + d] = f
T = {k: table(v) for k, v in paths.items()}
rows = []
for k, M in T.items():
    f, w = stats(M); bf, bw = stats(M[IDX]); q = lambda a: np.percentile(a, [2.5, 97.5])
    fl, fh = q(bf); wl, wh = q(bw)
    rows.append([k, *(round(float(x), 2) for x in (f, fl, fh, (fh - fl) / 2, w, wl, wh, (wh - wl) / 2))])
with open(O / "all_systems_ci.csv", "w") as h:
    c = csv.writer(h); c.writerow("system f1 f1_lo f1_hi f1_half wrong w_lo w_hi w_half".split()); c.writerows(rows)
print("CIs for", len(rows), "system rows")

print("\n== paired: small reader + stage minus big single reader (search)")
pairs = []
for a in ("zs_qwen3vl_2b | decide_vt", "zs_qwen3vl_4b | decide_vt", "zs_qwen3vl_8b | decide_vt", "2b_rl | decide_vt", "4b_rl | decide_vt", "cheap9 (main) | decide_vt", "gemma3_4b_full_rl | decide_vt", "trained_2b_rl | search", "trained_8b_rl | search"):
    for b in ("zs_Qwen3-VL-235B-A22B-Instruct | search", "zs_gemma-4-31B-it | search", "zs_gemma4_31b | decide_vt"):
        fa, wa = stats(T[a]); fb, wb = stats(T[b]); BA, BB = stats(T[a][IDX]), stats(T[b][IDX])
        d, dw = BA[0] - BB[0], BA[1] - BB[1]
        r = dict(a=a, b=b, f1_a=fa, f1_b=fb, diff=fa - fb, ci=np.percentile(d, [2.5, 97.5]).tolist(), p=max(1e-4, 2 * min((d <= 0).mean(), (d >= 0).mean())), wrong_diff=wa - wb, wrong_ci=np.percentile(dw, [2.5, 97.5]).tolist())
        pairs.append({k: (v if not isinstance(v, np.generic) else float(v)) for k, v in r.items()})
        print(f"{a:32s} - {b:42s} {fa:.1f} vs {fb:.1f}: {fa-fb:+.1f} [{r['ci'][0]:.1f}, {r['ci'][1]:.1f}] p={r['p']:.4f} | wrong {wa-wb:+.1f} [{r['wrong_ci'][0]:.1f}, {r['wrong_ci'][1]:.1f}]")
json.dump(pairs, open(O / "size_paired.json", "w"), indent=1)

print("\n== breakdowns (recall on gold test drugs)")
ann = {Path(a["image_filename"]).stem: a for a in json.load(open("normalized_gold_v1/merged_normalized_gold_annotations.json"))}
lex = sorted({name_key(l.strip()) for l in open("data/drug_lexicon_v3_train.txt") if l.strip()} - {""}); LS = set(lex)
freq = Counter(name_key(str(m["medication_name"])) for k in S2["train"] for m in ann[k].get("medications") or [] if m.get("medication_name"))
near = {}
def nn(k):
    if k not in near:
        c = process.extract(k, lex, scorer=Levenshtein.distance, limit=2, score_cutoff=3)
        d = [x[1] for x in c if x[0] != k]; near[k] = min(d) if d else 9
    return near[k]
bl = lambda k: {"list": "in list" if k in LS else "not in list", "train frequency": "0" if freq[k] == 0 else "1-2" if freq[k] < 3 else "3-9" if freq[k] < 10 else "10+",
                "nearest other list name (in-list gold)": None if k not in LS else "edit 1" if nn(k) == 1 else "edit 2" if nn(k) == 2 else "edit 3+",}
sysB = {"RPVD-8B alone": "trained_8b_rl | search", "RPVD-8B+stage": "cheap9 (main) | decide_vt", "RPVD-2B+stage": "2b_rl | decide_vt", "Gemma4-31B": "zs_gemma-4-31B-it | search", "Gemma4-31B+stage": "zs_gemma4_31b | decide_vt", "Haiku+stage": "closed_haiku55 | decide_vt", "Opus": "closed_claude-opus-5.5 | search", "Gemini": "closed_gemini-3.1-pro-preview | search", "Astra": "closed_gpt-6.2-astra | search", "Astra+stage": "astra k=1 | decide_vt_test"}
res = defaultdict(dict); n = {}; conf = {}
for s, k in sysB.items():
    df = pd.read_csv(paths[k]); g = df[df.category != "INS"].copy(); keys = g.gold_medication_name.map(lambda x: name_key(str(x))); hit = g.name_exact.astype(str) == "True"
    lab = keys.map(bl)
    for dim in ("list", "train frequency", "nearest other list name (in-list gold)"):
        v = lab.map(lambda d: d[dim])
        for b, sub in hit.groupby(v): res[(dim, b)][s] = round(100 * sub.mean(), 1); n[(dim, b)] = len(sub)
    fz = g[(g.category == "FUZZY") & ~hit]; e = [Levenshtein.distance(name_key(str(a)), name_key(str(b))) for a, b in zip(fz.gold_medication_name, fz.predicted_name_view)]
    conf[s] = {"paired wrong lines": len(e), "within 2 edits of gold": sum(x <= 2 for x in e)}
print("bucket".ljust(52), "n", *sysB)
for k in sorted(res): print(str(k).ljust(52), n[k], *[res[k].get(s) for s in sysB])
print("wrong names within 2 edits of the gold:", conf)
json.dump({"recall": {"|".join(k): {"n": n[k], **v} for k, v in res.items()}, "lookalike": conf}, open(O / "breakdowns.json", "w"), indent=1)
print("example names in list v3:", {x: name_key(x) in LS for x in ("betaloc", "amoxil", "amoclan", "urosolvine", "celebrex")}, "| nearest to amoclan:", process.extract(name_key("amoclan"), lex, scorer=Levenshtein.distance, limit=4))
