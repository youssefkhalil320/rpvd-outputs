#!/usr/bin/env python3
"""Paired page-level bootstrap of the wrong-drug rate (wrong real drugs per predicted line) between two systems.

Reads two per_medication.csv files from evaluate_real_fields_from_fulltext.py and recounts the evaluator's safety
metric per page: a predicted line is a wrong real drug when it is a fuzzy (non-exact) match or an insertion and its
leading 1-3 words name a drug in --safety-lexicon. Pages are resampled jointly; the statistic is a ratio of sums.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_real_fields_from_fulltext import clean_pred_line, norm


def page_counts(path: Path, drug_keys: set[str]) -> dict[str, tuple[int, int]]:
    def real(line) -> bool:
        words = clean_pred_line(str(line)).split()
        return any("".join(words[:k]) in drug_keys for k in range(1, min(3, len(words)) + 1))

    counts = defaultdict(lambda: [0, 0])
    for row in pd.read_csv(path).itertuples():
        c = counts[row.image_id]
        if row.category in ("EXACT", "FUZZY", "INS"):
            c[1] += 1
            exact = str(row.name_exact) == "True"
            if (row.category == "FUZZY" and not exact or row.category == "INS") and real(row.raw_prediction):
                c[0] += 1
    return {k: tuple(v) for k, v in counts.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--safety-lexicon", type=Path, default=Path("data/drug_lexicon_v2_external.txt"))
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    keys = {l.replace(" ", "") for l in (norm(x) for x in args.safety_lexicon.read_text(encoding="utf-8").splitlines()) if l}
    a, b = page_counts(args.a, keys), page_counts(args.b, keys)
    pages = sorted(set(a) | set(b))
    A = np.array([a.get(p, (0, 0)) for p in pages], dtype=float)
    B = np.array([b.get(p, (0, 0)) for p in pages], dtype=float)
    rate = lambda M, idx: M[idx, 0].sum() / max(M[idx, 1].sum(), 1)
    full = np.arange(len(pages))
    ra, rb = rate(A, full), rate(B, full)
    rng = np.random.default_rng(args.seed)
    diffs = np.empty(args.bootstrap)
    for i in range(args.bootstrap):
        idx = rng.integers(0, len(pages), len(pages))
        diffs[i] = rate(A, idx) - rate(B, idx)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    print(json.dumps({"pages": len(pages), "rate_a": ra, "rate_b": rb, "diff_a_minus_b": ra - rb,
                      "diff_95ci": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                      "p_two_sided": float(min(1.0, p)),
                      "wrong_a": int(A[:, 0].sum()), "lines_a": int(A[:, 1].sum()),
                      "wrong_b": int(B[:, 0].sum()), "lines_b": int(B[:, 1].sum())}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
