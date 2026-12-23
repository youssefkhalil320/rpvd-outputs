#!/usr/bin/env python3
"""J4-noreader: threshold (and weights) on dev, one test score. Usage: score_noreader.py"""
import json
from pathlib import Path
import numpy as np
import evaluate_real_fields_from_fulltext as ev
from fair_compare import evaluate, write
from rl_reward import _golds
from slot_vote import page_score
ev.NAME_MATCH = "canonical"
D = Path("outputs/final_gaps/noreader")
rows = {(m, s): [json.loads(l) for f in sorted((D / m).glob(f"{s}_s*.jsonl")) for l in f.open()] for m in ("v1", "base") for s in ("dev", "test")}
for (m, s), r in rows.items():
    assert len({x["key"] for x in r}) == {"dev": 300, "test": 700}[s], (m, s, len(r))
def lines(r, tau):
    best = {}
    for n, p in r["names"].items():  # one line per canonical name
        k = ev.name_key(n)
        if p >= tau and p > best.get(k, (0, ""))[0]: best[k] = (p, n)
    return [n for _, n in sorted(best.values(), reverse=True)]
grid = []
for m in ("v1", "base"):
    golds = [_golds(r["gold_medications"]) for r in rows[m, "dev"]]
    for tau in np.r_[np.arange(.5, .95, .05), np.arange(.95, .9999, .005)]:
        c = np.array([page_score(g, lines(r, tau)) for g, r in zip(golds, rows[m, "dev"])]).sum(0)
        grid.append((200 * c[0] / (c[1] + c[2]), m, round(float(tau), 4)))
f, m, tau = max(grid)
print("dev choice", m, tau, round(f, 2), "| best per weights", {w: max(g for g in grid if g[1] == w) for w in ("v1", "base")})
out = [{**{k: r[k] for k in ("key", "image_filename", "gold_medications")}, "full_text": lines(r, tau)} for r in rows[m, "test"]]
res = evaluate(write(out, D / "test_pred.jsonl"), "test", D / "test_eval", 1000)
(D / "result.json").write_text(json.dumps({"dev_f1": f, "weights": m, "tau": tau, "test": res, "dev_grid": grid}, indent=1)); print(res)
