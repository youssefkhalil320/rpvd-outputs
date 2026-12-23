#!/usr/bin/env python3
"""Real test examples for Figures 2 and 5: rebuild the main system's per-slot keep/drop decisions
(same dev refit as slot_decide.py --verifier, tau/switch as in outputs/cheap9/decide_vt/result.json)
and search all test pages for lines that show each figure's story with the verbatim nine readings."""
import json, glob, sys
from pathlib import Path
import numpy as np
import evaluate_real_fields_from_fulltext as ev
from evaluate_real_fields_from_fulltext import name_key
from rl_reward import _golds
import slot_decide as sd
from slot_vote import Slot, slot_label

ev.NAME_MATCH = "canonical"
load = lambda p: [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]
dev, test = load("outputs/cheap9/dev_slots_vt.jsonl"), load("outputs/cheap9/test_slots_vt.jsonl")
X = [np.array([sd.features(s, True) for s in p["slots"]]).reshape(-1, 18) for p in dev]
y = [np.array([s["label"] for s in p["slots"]], float) for p in dev]
model = sd.fit(np.vstack(X), np.concatenate(y))
R = json.loads(Path("outputs/cheap9/decide_vt/result.json").read_text()); tau, switch = R["tau"], R["switch"]
pred = {r["key"]: r["full_text"] for r in load("outputs/cheap9/decide_vt/test_pred.jsonl")}
opts = {}
for f in glob.glob("outputs/cheap9/verifier/test_s*.jsonl"):
    for r in load(f): opts[(r["key"], r["slot"])] = dict(zip(r["options"], r["probs"]))
ans = {r["key"]: r for r in load("outputs/cheap9/test_answers.jsonl")}

def is_gold(text, golds):
    return int(any(name_key(g.medication_name) == name_key(ev.best_pred_view(text, g.medication_name)) for g in golds))

out, mism = {}, 0
for page in test:
    k = page["key"]; golds = _golds(page["gold_medications"])
    probs = sd.predict(model, np.array([sd.features(s, True) for s in page["slots"]]).reshape(-1, 18))
    lines = sd.page_lines(page, probs, tau, switch)
    mism += lines != pred[k]
    slots = []
    for i, (s, p) in enumerate(zip(page["slots"], probs)):
        v = s["verifier"]; ren = v["choice"] not in (None, "NONE") and v["p_choice"] >= switch and v["choice"] != s["name"]
        final = v["choice"] if ren else s["name"]
        slots.append(dict(i=i, name=s["name"], text=s["text"], raw=s["raw_lines"], n=s["features"]["support_n"],
                          greedy=bool(s["features"]["in_greedy"]), keep=round(float(p), 4), kept=bool(p >= tau),
                          renamed_to=v["choice"] if ren else None, v_choice=v["choice"], v_p=v["p_choice"],
                          options={a: round(b, 4) for a, b in sorted(opts.get((k, i), {}).items(), key=lambda t: -t[1])},
                          gold_before=is_gold(s["text"], golds), gold_after=is_gold(final, golds)))
    out[k] = dict(key=k, gold=[g.medication_name for g in golds], readings=page["raw_answers"], slots=slots, output=lines)
print("pages", len(out), "mismatch with saved test_pred:", mism, file=sys.stderr)
json.dump(dict(tau=tau, switch=switch, pages=out), open(sys.argv[1], "w"), ensure_ascii=False)
