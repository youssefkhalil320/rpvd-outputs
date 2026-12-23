#!/usr/bin/env python3
"""Paired dev gate between a new system A and its reference B (pre-registered gates of the Dec 8 round).

Both inputs are dev prediction files with a `full_text` list per page (e.g. slot_decide.py's dev_oof_pred.jsonl).
Alternatively B can be a fair_compare system re-scored at its dev-chosen search setting (--b-fair-compare DIR).
Both are scored with the evaluator on the dev split; pages are resampled jointly (10,000, seed 42) for:
  - F1 difference A - B: one-sided p of (gain <= 0), and the one-sided 95% lower bound;
  - wrong-drug per predicted line difference A - B (wrongdrug_paired.page_counts): one-sided p for A lower,
    one-sided p for A higher.
Usage: score_dev_gate.py --a A.jsonl (--b B.jsonl | --b-fair-compare DIR) --outdir OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_models_bootstrap import f1 as f1_arr, per_image
from fair_compare import Searcher, evaluate, load, searched, write
from evaluate_real_fields_from_fulltext import norm
from wrongdrug_paired import page_counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path)
    ap.add_argument("--b-fair-compare", type=Path)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--split", default="dev", help="dev for gates; test only for a pre-registered, gated test look")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    res_a = evaluate(args.a, args.split, args.outdir / "a_eval", 1)
    if args.b_fair_compare:
        params = json.loads((args.b_fair_compare / "result.json").read_text())["search"]["chosen_on_dev"]["params"]
        rows = load(args.b_fair_compare / "dev_raw.jsonl", "lines")
        searcher = Searcher(Path("data/drug_lexicon_v3_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"),
                            Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                            Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
        b_path = write(searched(searcher, rows, tuple(params), False), args.outdir / "b_dev_best.jsonl")
    else:
        b_path = args.b
    res_b = evaluate(b_path, args.split, args.outdir / "b_eval", 1)
    csv_a, csv_b = args.outdir / "a_eval/per_medication.csv", args.outdir / "b_eval/per_medication.csv"

    a, b = per_image(csv_a), per_image(csv_b)
    ids = sorted(set(a.index) | set(b.index))
    a, b = a.reindex(ids, fill_value=0), b.reindex(ids, fill_value=0)
    keys = {l.replace(" ", "") for l in (norm(x) for x in Path("data/drug_lexicon_v2_external.txt").read_text(encoding="utf-8").splitlines()) if l}
    wa, wb = page_counts(csv_a, keys), page_counts(csv_b, keys)
    WA = np.array([wa.get(p, (0, 0)) for p in ids], dtype=float)
    WB = np.array([wb.get(p, (0, 0)) for p in ids], dtype=float)

    idx = np.random.default_rng(42).integers(0, len(ids), size=(args.bootstrap, len(ids)))
    s = lambda df, c: df[c].values[idx].sum(axis=1)
    df1 = f1_arr(s(a, "exact"), s(a, "gold"), s(a, "pred")) - f1_arr(s(b, "exact"), s(b, "gold"), s(b, "pred"))
    rate = lambda M: M[idx, 0].sum(axis=1) / np.maximum(M[idx, 1].sum(axis=1), 1)
    dwd = rate(WA) - rate(WB)
    full_rate = lambda M: M[:, 0].sum() / max(M[:, 1].sum(), 1)
    out = {
        "pages": len(ids),
        "a": {k: round(100 * v, 2) for k, v in res_a.items()} | {"wrong_drug_recount": round(100 * full_rate(WA), 2)},
        "b": {k: round(100 * v, 2) for k, v in res_b.items()} | {"wrong_drug_recount": round(100 * full_rate(WB), 2)},
        "f1_gain": round(100 * (res_a["f1"] - res_b["f1"]), 2),
        "f1_gain_95ci": [round(100 * float(np.percentile(df1, q)), 2) for q in (2.5, 97.5)],
        "f1_gain_one_sided_95_lower": round(100 * float(np.percentile(df1, 5)), 2),
        "p_f1_gain_le_0": round(max(1e-4, float((df1 <= 0).mean())), 4),
        "wrong_drug_diff": round(100 * (full_rate(WA) - full_rate(WB)), 2),
        "wrong_drug_diff_95ci": [round(100 * float(np.percentile(dwd, q)), 2) for q in (2.5, 97.5)],
        "p_wrong_drug_a_not_lower": round(max(1e-4, float((dwd >= 0).mean())), 4),
        "p_wrong_drug_a_not_higher": round(max(1e-4, float((dwd <= 0).mean())), 4),
    }
    (args.outdir / "gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
