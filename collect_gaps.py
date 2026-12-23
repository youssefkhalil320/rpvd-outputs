#!/usr/bin/env python3
"""Final table for J4-J6 and A4: test F1 / wrong-drug with CIs and paired differences to the named reference."""
import json
from pathlib import Path
import numpy as np
from gaps_stats import IDX, stats, table
G, FC = "outputs/final_gaps/", "outputs/fair_compare/"
R = {"main": "outputs/cheap9/decide_vt", "noverifier": "outputs/generality/pipeline/8b_rl/decide_noverifier", "8b search": FC + "ours_8b_final_reader/|test_search_eval",
     "zs8b search": FC + "zs_Qwen3-VL-8B-Instruct/|test_search_eval", "gemma31b search": FC + "zs_gemma-4-31B-it/|test_search_eval", "2b seed 42": "outputs/generality/pipeline/2b_rl/decide_vt"}
load = lambda p: json.loads(Path(p).read_text()) if Path(p).exists() else None
rows = [(f"J4 {m}", f"{G}noimage/{d}/decide_vt", ref) for m, d in (("blank image", "blank"), ("trained without image", "none")) for ref in ("main", "noverifier")]
rows += [("J4 no reader", G + "noreader/|test_eval", "main")]
for r in ("rpvd8b", "zs8b"):
    dev = {b: load(f"{G}trie/scored/{r}_beam{b}/result.json") for b in (1, 5)}
    if all(dev.values()):
        b = max(dev, key=lambda x: dev[x]["raw"]["dev"]["f1"]); print("trie", r, "dev raw", {x: round(100 * dev[x]["raw"]["dev"]["f1"], 2) for x in dev}, "-> beam", b)
        rows += [(f"J5 trie {r} beam {b}", f"{G}trie/scored/{r}_beam{b}/|test_raw_eval", ref) for ref in (["8b search", "main"] if r == "rpvd8b" else ["zs8b search"])]
for r, ref in (("rpvd8b", "8b search"), ("zs8b", "zs8b search"), ("gemma31b", "gemma31b search")):
    x = load(f"{G}retrieval/scored/{r}/result.json")
    if x:
        a, b = x["raw"]["dev"]["f1"], x["search"]["chosen_on_dev"]["f1"]; v = "raw" if a > b else "search"; print("retrieval", r, "dev raw %.2f search %.2f ->" % (100 * a, 100 * b), v, "| test raw %.2f" % (100 * x["raw"]["test"]["f1"]))
        rows.append((f"J5 retrieval {r} ({v})", f"{G}retrieval/scored/{r}/|test_{v}_eval", ref))
rows += [(f"J6 {m} {r[:8]}", f"{G}linker/{r}__{m}", ref) for r, ref in (("ours_8b_final_reader", "8b search"), ("zs_Qwen3-VL-8B-Instruct", "zs8b search")) for m in ("levenshtein", "char_ngram", "sapbert", "sapbert_xlmr")]
rows += [(f"A4 2B seed {s}", f"outputs/paper/pipeline/2b_main_seed{s}/decide_vt", "2b seed 42") for s in (1, 2)]
path = lambda p: (p.replace("|", "") if "|" in p else p + "/test_eval") + "/per_medication.csv"
out = []
for name, p, ref in rows:
    if not Path(path(p)).exists(): print("MISSING", name); continue
    A, B = table(path(p)), table(path(R[ref])); a, b, ba, bb = stats(A), stats(B), stats(A[IDX]), stats(B[IDX])
    q = lambda x: [round(float(v), 2) for v in np.percentile(x, [2.5, 97.5])]
    tp, g, n = A[:, 0].sum(), A[:, 1].sum(), A[:, 2].sum(); d = ba[0] - bb[0]
    r = dict(name=name, ref=ref, f1=round(float(a[0]), 2), f1_ci=q(ba[0]), precision=round(100 * tp / n, 2), recall=round(100 * tp / g, 2), wrong=round(float(a[1]), 2), wrong_ci=q(ba[1]),
             diff=round(float(a[0] - b[0]), 2), diff_ci=q(d), p=float(max(1e-4, 2 * min((d <= 0).mean(), (d >= 0).mean()))), wrong_diff=round(float(a[1] - b[1]), 2), wrong_diff_ci=q(ba[1] - bb[1]))
    out.append(r); print(f"{name:34s} F1 {r['f1']} {r['f1_ci']} P {r['precision']} R {r['recall']} wrong {r['wrong']} {r['wrong_ci']} | vs {ref} {r['diff']:+} {r['diff_ci']} p={r['p']:.4f} wrong {r['wrong_diff']:+} {r['wrong_diff_ci']}")
Path(G + "j456_table.json").write_text(json.dumps(out, indent=1))
