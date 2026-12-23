#!/usr/bin/env python3
"""Prescription-level clinical context for the keep/drop + rename decision (proposal 2).

Each slot gets context features computed against the page's other confident slots (support >= 0.5, excluding
itself): indication coherence and ingredient co-prescription PMI (drug_context.DrugContext) of its current
name, and of the verifier's choice; plus whether indication data exists. Variant `rerank` also re-scores the
verifier options: p'(o) proportional to p(o) * exp(lambda * coherence(o)), which changes the verifier choice
used for renaming. Everything is chosen by 5-fold page CV on dev (slot_decide); the chosen variant can then be
scored once on test with the paired bootstrap against the current best.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import slot_decide
from drug_context import DrugContext

CTX = ["ctx_coh", "ctx_pmi", "ctx_info", "ctx_coh_choice"]


def add_context(pages, ctx: DrugContext, verifier_raw: dict | None, lam: float):
    for page in pages:
        anchors = [(i, s["name"]) for i, s in enumerate(page["slots"]) if s["features"]["support"] >= 0.5]
        for i, s in enumerate(page["slots"]):
            others = [n for j, n in anchors if j != i]
            f = s["features"]
            f["ctx_coh"] = ctx.coherence(s["name"], others)
            f["ctx_pmi"] = ctx.copmi(s["name"], others)
            f["ctx_info"] = float(ctx.has_info(s["name"]))
            v = s.get("verifier") or {}
            choice = v.get("choice")
            if verifier_raw is not None and lam:
                r = verifier_raw.get((page["key"], i))
                if r:
                    scores = [p * math.exp(lam * (ctx.coherence(o, others) if o != "NONE" else 0.0))
                              for o, p in zip(r["options"], r["probs"])]
                    z = sum(scores) or 1.0
                    best = max(range(len(scores)), key=scores.__getitem__)
                    choice = r["options"][best]
                    v = dict(v, choice=choice, p_choice=scores[best] / z)
                    s["verifier"] = v
            f["ctx_coh_choice"] = ctx.coherence(choice, others) if choice not in (None, "NONE") else 0.0
    return pages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--dev-verifier", required=True)
    parser.add_argument("--test-verifier", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    parser.add_argument("--run-test", type=float, help="Score this lambda (with context features) once on test")
    parser.add_argument("--baseline", type=Path, default=Path("outputs/more_samples/c3_rl16_sft16/decide_vt_test/test_eval/per_medication.csv"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    ctx = DrugContext()
    raw = {}
    for name, pattern in (("dev", args.dev_verifier), ("test", args.test_verifier)):
        raw[name] = {(r["key"], r["slot"]): r for f in sorted(glob.glob(pattern)) for r in map(json.loads, open(f))}
    slot_decide.BASE = slot_decide.BASE + CTX
    load = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    import subprocess, sys
    results = {}
    lambdas = [args.run_test] if args.run_test is not None else args.lambdas
    for lam in lambdas:
        dev = add_context(load(args.dev_slots), ctx, raw["dev"], lam)
        tag = f"lam{lam}"
        dev_path = args.outdir / f"dev_{tag}.jsonl"
        dev_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in dev))
        cmd = [sys.executable, "-c",
               "import sys, slot_decide, context_decide; slot_decide.BASE = slot_decide.BASE + context_decide.CTX; "
               "sys.argv = sys.argv[1:]; slot_decide.main()",
               "slot_decide.py", "--dev-slots", str(dev_path), "--outdir", str(args.outdir / f"decide_{tag}"), "--verifier"]
        if args.run_test is not None:
            test = add_context(load(args.test_slots), ctx, raw["test"], lam)
            test_path = args.outdir / f"test_{tag}.jsonl"
            test_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in test))
            cmd += ["--test-slots", str(test_path), "--baseline", str(args.baseline)]
        else:
            cmd += ["--test-slots", "/dev/null", "--no-test"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = json.loads((args.outdir / f"decide_{tag}" / "result.json").read_text())
        results[tag] = {"dev_cv": {k: v for k, v in r["dev_cv"].items() if k != "fold_choices"},
                        "weights": {k: r["weights"].get(k) for k in CTX}, "test": r.get("test"),
                        "paired": r.get("test_paired_vs_baseline")}
        print(tag, json.dumps({k: results[tag][k] for k in ("dev_cv", "weights", "test")}), flush=True)
    (args.outdir / ("test_result.json" if args.run_test is not None else "dev_results.json")).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
