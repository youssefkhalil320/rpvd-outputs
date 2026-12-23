#!/usr/bin/env python3
"""S5 ceiling check (pre-registered): on dev pages whose detected line count (multiview free detections) exceeds
the median line count of the 9 cheap9 readings, count gold drugs that the existing crop readings recover but no
cheap9 page reading does. Generous: a crop reading within CER 0.2 of gold counts; the cheap9 drug must be lost at
the reading stage (never_read / far_misread). Run S5 only if the count is >= 20."""
import glob, json, re
from collections import defaultdict
import numpy as np, pandas as pd
import evaluate_real_fields_from_fulltext as ev
from evaluate_real_fields_from_fulltext import name_key, best_pred_view, safe_cer
ev.NAME_MATCH = "canonical"
from slot_vote import parse
cmap = json.load(open("outputs/multiview/crop_map_dev.json"))
boxes = defaultdict(int)
for k, v in cmap.items(): boxes[v["page"]] += 1
reads = defaultdict(list)
for f in glob.glob("outputs/multiview/cropread_dev_s*.jsonl"):
    for r in map(json.loads, open(f)):
        page = cmap[r["key"]]["page"]
        for t in [r["greedy"]] + r["samples"]:
            reads[page] += parse(t) or []
d = pd.read_csv("outputs/error_analysis/cheap9_dev/per_drug.csv")
pages = {json.loads(l)["key"]: json.loads(l) for l in open("outputs/cheap9/dev_slots_vt.jsonl")}
trig = {k for k, p in pages.items() if boxes.get(k, 0) > np.median([len(a or []) for a in p["raw_answers"]])}
lost = d[d.stage.isin(["never_read", "far_misread"])]
rec = [r for r in lost.itertuples() if r.key in trig and any(safe_cer(name_key(r.gold), name_key(best_pred_view(x, r.gold))) <= 0.2 for x in reads.get(r.key, []))]
rec_all = [r for r in lost.itertuples() if any(safe_cer(name_key(r.gold), name_key(best_pred_view(x, r.gold))) <= 0.2 for x in reads.get(r.key, []))]
res = {"triggered_pages": len(trig), "pages_with_detections": len(boxes), "reading_stage_losses": len(lost),
       "recovered_on_triggered_pages": len(rec), "recovered_any_page": len(rec_all),
       "examples": [(r.gold, r.key) for r in rec[:10]], "decision": "run S5" if len(rec) >= 20 else "below ceiling, not run"}
json.dump(res, open("outputs/round_dec03/s5_ceiling.json", "w"), indent=1); print(json.dumps(res, indent=1))
