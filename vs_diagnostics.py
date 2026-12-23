#!/usr/bin/env python3
"""Verifier-size ablation: dev-side diagnostics (outputs/verifier_size/PREREGISTRATION.md). Uses NO test labels.

For every (verifier, reader) system, including the 8B verifier v1 reference systems:
  1. dev CV F1 (from slot_decide.py result.json, run with --no-test for the new verifiers)
  2. verifier item accuracy on the shared cross-fitted dev items (overall / positive) from train_verifier.py
  3. slot-level verifier accuracy on dev: slots the system keeps (out-of-fold) whose right name (a gold name of the
     page, canonical match) is among the verifier's options -> share where the verifier's top choice is that name
  4. dev AURC of the verifier probability (v_top) and of the keep probability as line selectors, out-of-fold dev lines
Writes outputs/verifier_size/dev_diagnostics.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import name_key
from risk_control import build_lines

O = Path("outputs/verifier_size")
SYSTEMS = {
    "8b_r8b (reference)": ("outputs/cheap9", "outputs/cheap9/verifier", "outputs/verifier_8b_v1"),
    "8b_r2b (reference)": ("outputs/generality/pipeline/2b_rl", "outputs/generality/pipeline/2b_rl/verifier", "outputs/verifier_8b_v1"),
}
for v in ("2b", "4b"):
    for r in ("r8b", "r2b"):
        SYSTEMS[f"{v}_{r}"] = (str(O / f"{v}_{r}"), str(O / f"{v}_{r}/verifier"), str(O / f"verifier_{v}"))


def aurc(lines, key):
    ranked = sorted(lines, key=lambda r: -r[key])
    err, tot = 0, 0.0
    for i, r in enumerate(ranked, 1):
        err += not r["correct"]; tot += err / i
    return tot / max(len(ranked), 1)


def main() -> int:
    evaluator.NAME_MATCH = "canonical"
    out = {}
    for name, (d, vdir, vtrain) in SYSTEMS.items():
        d = Path(d)
        dev_vt = d / "dev_slots_vt.jsonl"
        if not dev_vt.exists():
            out[name] = "not ready"; continue
        res = d / ("decide_dev" if (d / "decide_dev/result.json").exists() else "decide_vt") / "result.json"
        dev_cv = json.loads(res.read_text())["dev_cv"]
        summ = json.loads((Path(vtrain) / "dev_eval/summary.json").read_text())
        best = max(summ, key=lambda r: r["accuracy"])
        # out-of-fold dev lines (test slots are only passed through to satisfy the signature; their lines are unused)
        test_vt = d / "test_slots_vt.jsonl"
        dev_pages, _, dev_lines, _, _, _, _ = build_lines(dev_vt, test_vt)
        by_key = {p["key"]: p for p in dev_pages}
        for r in dev_lines:
            r["v_top"] = float(by_key[r["key"]]["slots"][r["slot"]]["verifier"]["v_top"])
        options = {}
        for f in Path(vdir).glob("dev_s*.jsonl"):
            for l in f.read_text().splitlines():
                if l.strip():
                    x = json.loads(l); options[(x["key"], x["slot"])] = x
        n_ans = n_ok = 0
        for r in dev_lines:
            x = options.get((r["key"], r["slot"]))
            if x is None:
                continue
            golds = {name_key(g.get("medication_name") or g.get("name") or "") for g in by_key[r["key"]]["gold_medications"]} - {""}
            right = [o for o in x["options"] if o != "NONE" and name_key(o) in golds]
            if not right:
                continue
            n_ans += 1
            top = x["options"][max(range(len(x["probs"])), key=lambda j: x["probs"][j])]
            n_ok += top in right
        out[name] = {"dev_cv_f1": round(100 * dev_cv["f1"], 2), "dev_cv_p": round(100 * dev_cv["precision"], 2),
                     "dev_cv_r": round(100 * dev_cv["recall"], 2),
                     "verifier_epoch": best["epoch"], "item_acc": round(100 * best["accuracy"], 1),
                     "item_positive_acc": round(100 * best["positive_accuracy"], 1),
                     "kept_answerable_slots": n_ans, "kept_answerable_acc": round(100 * n_ok / max(n_ans, 1), 1),
                     "dev_aurc_verifier": round(aurc(dev_lines, "v_top"), 4), "dev_aurc_keep": round(aurc(dev_lines, "p"), 4),
                     "dev_lines": len(dev_lines)}
        print(name, out[name], flush=True)
    (O / "dev_diagnostics.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
