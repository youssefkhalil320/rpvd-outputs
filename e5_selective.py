#!/usr/bin/env python3
"""E5 selective prediction: risk-coverage per selector, named operating points and calibration.

Lines and their keep/drop confidences come from risk_control.build_lines (out-of-fold on dev, refit for test).
Selectors, each a per-line score where higher = more trusted:
  keep      the keep/drop classifier probability (what the system uses)
  verifier  the trained verifier's top-option probability for the line's slot (v_top)
  votes     the share of the 9 readings that support the slot (support)
Operating points: for a target wrong-line rate alpha, the threshold is the loosest one whose DEV error is <= alpha
(dev out-of-fold); it is then applied once to test. Page level: a page is auto-accepted when every output line on it
passes the threshold, and correct when every accepted line is correct and no gold drug is missing.
Calibration: expected calibration error (10 equal-width bins) and a reliability table for the keep probability.
Writes <outdir>/e5.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from risk_control import build_lines
from rl_reward import _golds

ALPHAS = (0.05, 0.10, 0.15, 0.20)


def scores(pages, lines):
    by_key = {p["key"]: p for p in pages}
    for r in lines:
        slot = by_key[r["key"]]["slots"][r["slot"]]
        r["keep"] = r["p"]
        r["verifier"] = float(slot["verifier"]["v_top"])
        r["votes"] = float(slot["features"]["support"])
    return lines


def at(lines, selector, threshold):
    acc = [r for r in lines if r[selector] >= threshold]
    return len(acc) / max(len(lines), 1), sum(not r["correct"] for r in acc) / max(len(acc), 1), len(acc)


def operating_points(dev_lines, test_lines, selector):
    grid = sorted({r[selector] for r in dev_lines}, reverse=True)
    out = {}
    for alpha in ALPHAS:
        chosen = None
        for th in grid:  # loosest threshold whose dev error is still <= alpha
            cov, err, n = at(dev_lines, selector, th)
            if n >= 20 and err <= alpha:
                chosen = th
        if chosen is None:
            out[str(alpha)] = None
            continue
        dcov, derr, _ = at(dev_lines, selector, chosen)
        tcov, terr, tn = at(test_lines, selector, chosen)
        out[str(alpha)] = {"threshold": chosen, "dev_coverage": dcov, "dev_error": derr,
                           "test_coverage": tcov, "test_error": terr, "test_lines": tn}
    return out


def aurc(lines, selector):
    """Area under the risk-coverage curve (lower is better), lines ranked by the selector."""
    ranked = sorted(lines, key=lambda r: -r[selector])
    errors = np.cumsum([not r["correct"] for r in ranked])
    return float(np.mean(errors / np.arange(1, len(ranked) + 1)))


def curve(lines, selector, fracs=np.arange(0.05, 1.0001, 0.05)):
    ranked = sorted(lines, key=lambda r: -r[selector])
    rows = []
    for f in fracs:
        top = ranked[:max(1, round(f * len(ranked)))]
        rows.append({"coverage": round(float(f), 2), "error": sum(not r["correct"] for r in top) / len(top),
                     "wrong_real": sum(r["wrong_real"] for r in top) / len(top)})
    return rows


def calibration(lines, bins=10):
    p = np.array([r["keep"] for r in lines]); y = np.array([r["correct"] for r in lines], dtype=float)
    edges = np.linspace(0, 1, bins + 1); table, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_p": float(p[m].mean()), "accuracy": float(y[m].mean())})
            ece += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return {"ece": float(ece), "table": table}


def page_points(pages, dev_lines, test_lines, annotations, dev_pages):
    def per_page(page_list, lines):
        rows = {}
        for r in lines:
            rows.setdefault(r["key"], []).append(r)
        out = []
        for p in page_list:
            ls = rows.get(p["key"], [])
            n_gold = len(_golds(annotations[p["key"]].get("medications") or []))
            if not ls:
                continue
            ok = all(r["correct"] for r in ls) and sum(r["correct"] for r in ls) >= n_gold
            out.append({"min_keep": min(r["keep"] for r in ls), "ok": ok})
        return out

    dev_rows, test_rows = per_page(dev_pages, dev_lines), per_page(pages, test_lines)
    grid = sorted({r["min_keep"] for r in dev_rows}, reverse=True)
    res = {}
    for alpha in ALPHAS:
        chosen = None
        for th in grid:
            acc = [r for r in dev_rows if r["min_keep"] >= th]
            if len(acc) >= 10 and sum(not r["ok"] for r in acc) / len(acc) <= alpha:
                chosen = th
        if chosen is None:
            res[str(alpha)] = None
            continue
        acc = [r for r in test_rows if r["min_keep"] >= chosen]
        res[str(alpha)] = {"threshold": chosen, "test_page_coverage": len(acc) / len(test_rows),
                           "test_page_error": sum(not r["ok"] for r in acc) / max(len(acc), 1), "test_pages": len(acc)}
    res["all_pages_fully_correct"] = sum(r["ok"] for r in test_rows) / len(test_rows)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-slots", type=Path, required=True)
    parser.add_argument("--test-slots", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    dev, test, dev_lines, test_lines, annotations, _, _ = build_lines(args.dev_slots, args.test_slots)
    dev_lines, test_lines = scores(dev, dev_lines), scores(test, test_lines)
    result = {"lines": {"dev": len(dev_lines), "test": len(test_lines)},
              "test_error_all_lines": sum(not r["correct"] for r in test_lines) / len(test_lines),
              "selectors": {}, "calibration": {"dev_oof": calibration(dev_lines), "test": calibration(test_lines)},
              "pages": page_points(test, dev_lines, test_lines, annotations, dev)}
    for sel in ("keep", "verifier", "votes"):
        result["selectors"][sel] = {"test_aurc": aurc(test_lines, sel), "operating_points": operating_points(dev_lines, test_lines, sel),
                                    "test_curve": curve(test_lines, sel)}
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "e5.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "selectors"} | {
        "selectors": {s: {"test_aurc": round(v["test_aurc"], 4), "operating_points": v["operating_points"]}
                      for s, v in result["selectors"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
