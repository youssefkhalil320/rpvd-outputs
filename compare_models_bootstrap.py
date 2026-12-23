#!/usr/bin/env python3
"""Paired image-level bootstrap of name F1 between two evaluations of the same images.

Inputs are per_medication.csv files written by evaluate_real_fields_from_fulltext.py.
Every predicted line appears exactly once (EXACT/FUZZY pair or INS row) and every gold
medication exactly once (EXACT/FUZZY/OM), so per-image counts are recovered exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_real_fields_from_fulltext import TOLERANT_CER


def per_image(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    paired = df["category"].isin(["EXACT", "FUZZY"])
    df["exact"] = df["name_exact"].astype(str) == "True"
    df["tolerant"] = paired & (df["name_cer"] <= TOLERANT_CER)
    df["gold"] = df["category"] != "INS"
    df["pred"] = paired | (df["category"] == "INS")
    return df.groupby("image_id")[["exact", "tolerant", "gold", "pred"]].sum()


def f1(tp: np.ndarray, gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    p = np.divide(tp, pred, out=np.zeros_like(tp, dtype=float), where=pred > 0)
    r = np.divide(tp, gold, out=np.zeros_like(tp, dtype=float), where=gold > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, type=Path, help="per_medication.csv of model A")
    parser.add_argument("--b", required=True, type=Path, help="per_medication.csv of model B")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    a, b = per_image(args.a), per_image(args.b)
    ids = sorted(set(a.index) | set(b.index))
    a, b = a.reindex(ids, fill_value=0), b.reindex(ids, fill_value=0)
    if not (a["gold"].values == b["gold"].values).all():
        raise ValueError("Gold counts differ per image; the two files are not the same images")
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(ids), size=(args.bootstrap, len(ids)))
    out = {"images": len(ids), "bootstrap": args.bootstrap}
    for metric in ("exact", "tolerant"):
        sums = lambda df, col: df[col].values[idx].sum(axis=1)
        fa = f1(sums(a, metric), sums(a, "gold"), sums(a, "pred"))
        fb = f1(sums(b, metric), sums(b, "gold"), sums(b, "pred"))
        diff = fa - fb
        point = lambda df: float(f1(np.array([df[metric].sum()]), np.array([df["gold"].sum()]),
                                    np.array([df["pred"].sum()]))[0])
        out[metric] = {
            "f1_a": point(a), "f1_b": point(b), "diff_a_minus_b": point(a) - point(b),
            "diff_95ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            # Bootstrap p resolution is 1/B; 0 hits is reported as that bound.
            "p_two_sided": max(1 / args.bootstrap,
                               float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))),
        }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
