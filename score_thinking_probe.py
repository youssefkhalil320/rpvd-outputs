#!/usr/bin/env python3
"""Score one thinking-mode open model on dev, as pre-registered in outputs/thinking_probe/PREREGISTRATION.md.

1. Merge the shard files into <name>_dev.jsonl. A page is taken from the 16k rerun file when it exists.
   Then check: 300 pages, error counts, and overruns (thinking not closed within the budget).
2. Overrun rule: if more than 5% of pages overrun and no rerun file exists yet, write the overrun keys to
   <name>_overrun_keys.txt and exit with status 3, so the caller reruns them at 16,384.
3. Score exactly like fair_compare.py: robust parse of raw_response, raw dev F1, then the search v2 grid tuned
   on this model's own dev predictions. The dev-best predictions are re-scored for per-medication rows.
4. Gate: one-sided paired page bootstrap (10,000, seed 42) against thinking-off Gemma-4-31B, which is
   re-scored here with its own dev-chosen search setting. The gate passes if P(gain <= 0) < 0.05.

Usage: score_thinking_probe.py NAME THINKING_OFF_DEV_F1
"""
from __future__ import annotations

import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from compare_models_bootstrap import f1 as f1_arr, per_image
from fair_compare import Searcher, evaluate, load, searched, write

O = Path("outputs/thinking_probe")
REF_PRED = Path("outputs/zero_shot_fair/gemma-4-31B-it_dev.jsonl")
REF_RESULT = Path("outputs/fair_compare/zs_gemma-4-31B-it/result.json")


def merge(name: str) -> dict:
    rows = {}
    for f in sorted(glob.glob(str(O / f"{name}_dev_s*.jsonl"))):
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    rerun = O / f"{name}_dev_rerun16k.jsonl"
    if rerun.exists():
        for line in rerun.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    assert len(rows) == 300, f"{name}: {len(rows)}/300 dev pages"
    write(list(rows.values()), O / f"{name}_dev.jsonl")
    over = [k for k, r in rows.items() if r.get("overrun")]
    return {"pages": len(rows), "errors": sum(bool(r["error"]) for r in rows.values()), "overrun_keys": over,
            "overrun": len(over), "rerun16k_done": rerun.exists(),
            "mean_generated_tokens": round(float(np.mean([r.get("generated_tokens") or 0 for r in rows.values()])))}


def best_dev(rows, searcher, outdir: Path, params=None):
    """Search grid on dev (or a given setting); returns (best grid row, per_medication.csv of the best)."""
    if params is None:
        grid = []
        for alpha, beta, threshold, margin in itertools.product([0, 0.02, 0.05], [0, 0.05, 0.1], [0.3, 0.4, 0.5],
                                                                [0, 0.03, 0.08]):
            p = (alpha, beta, threshold, margin)
            path = write(searched(searcher, rows, p, False), outdir / "dev_search.jsonl")
            grid.append({"params": list(p), **evaluate(path, "dev", outdir / "dev_search_eval", 1)})
        (outdir / "dev_grid.json").write_text(json.dumps(grid, indent=1))
        params = max(grid, key=lambda g: g["f1"])["params"]
    path = write(searched(searcher, rows, tuple(params), False), outdir / "dev_best.jsonl")
    res = {"params": list(params), **evaluate(path, "dev", outdir / "dev_best_eval", 1)}
    return res, outdir / "dev_best_eval" / "per_medication.csv"


def main() -> int:
    name, off_f1 = sys.argv[1], float(sys.argv[2])
    out = O / "scored" / name
    out.mkdir(parents=True, exist_ok=True)
    m = merge(name)
    if m["overrun"] > 0.05 * m["pages"] and not m["rerun16k_done"]:
        (O / f"{name}_overrun_keys.txt").write_text("\n".join(m["overrun_keys"]) + "\n")
        print(f"{name}: {m['overrun']} of 300 pages overran 8,192 (> 5%): rerun at 16,384 required")
        return 3
    rows = load(O / f"{name}_dev.jsonl", "raw_response")
    parse = {h: sum(r["parse"] == h for r in rows) for h in ("json", "salvaged", "failed")}
    raw = evaluate(write(rows, out / "dev_raw.jsonl"), "dev", out / "dev_raw_eval", 1)
    searcher = Searcher(Path("data/drug_lexicon_v3_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"),
                        Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                        Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    best, csv_a = best_dev(rows, searcher, out)

    ref_dir = O / "scored" / "reference_gemma-4-31B-it_thinking_off"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_params = json.loads(REF_RESULT.read_text())["search"]["chosen_on_dev"]["params"]
    ref, csv_b = best_dev(load(REF_PRED, "raw_response"), searcher, ref_dir, ref_params)
    assert abs(100 * ref["f1"] - 50.9) < 0.06, f"reference does not reproduce 50.9: {100 * ref['f1']:.2f}"

    a, b = per_image(csv_a), per_image(csv_b)
    ids = sorted(set(a.index) | set(b.index))
    a, b = a.reindex(ids, fill_value=0), b.reindex(ids, fill_value=0)
    assert (a["gold"].values == b["gold"].values).all()
    idx = np.random.default_rng(42).integers(0, len(ids), size=(10000, len(ids)))
    s = lambda df, c: df[c].values[idx].sum(axis=1)
    diff = f1_arr(s(a, "exact"), s(a, "gold"), s(a, "pred")) - f1_arr(s(b, "exact"), s(b, "gold"), s(b, "pred"))
    p_one = max(1e-4, float((diff <= 0).mean()))
    result = {
        "model": name, **{k: v for k, v in m.items() if k != "overrun_keys"}, "parse": parse,
        "dev_raw_f1": round(100 * raw["f1"], 2),
        "dev_search": {k: (round(100 * v, 2) if isinstance(v, float) else v) for k, v in best.items()},
        "thinking_off_dev_f1_same_model": off_f1,
        "thinking_delta_same_model": round(100 * best["f1"] - off_f1, 2),
        "vs_gemma4_31b_thinking_off": {"ref_dev_f1": round(100 * ref["f1"], 2),
                                       "gain": round(100 * (best["f1"] - ref["f1"]), 2),
                                       "gain_95ci": [round(100 * float(np.percentile(diff, q)), 2) for q in (2.5, 97.5)],
                                       "p_one_sided_gain_le_0": round(p_one, 4)},
        "gate_test_look": bool(p_one < 0.05),
        "glm_trigger_delta_ge_3": bool(100 * best["f1"] - off_f1 >= 3.0),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
