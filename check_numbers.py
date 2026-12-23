#!/usr/bin/env python3
"""Re-score every released prediction file and compare with the score recorded when the paper was written.

Each released outputs/**/results.json records its scoring configuration (input file, gold, split, matching,
bootstrap seed and repetitions, safety lexicon). This script re-runs evaluate_real_fields_from_fulltext.py with
the same configuration on the released predictions and checks name F1 / precision / recall, the wrong-drug
rate and, with --ci, the bootstrap 95% interval of name F1.

Prerequisites: prepare_data.py and restore_gold.py.

Usage:
  python check_numbers.py                    # every checkable file, point estimates (about 1 h on 16 cores)
  python check_numbers.py --only cheap9      # files whose path contains 'cheap9'
  python check_numbers.py --ci               # also the bootstrap CIs (slower: 1,000 resamples per file)
  python check_numbers.py --write            # write the full scoring output (per_medication.csv, results.json, ...)
                                             # next to each results.json; the CI / paired-test scripts read these
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = [ROOT / "normalized_gold_v1/real_train_dev_test_split_v2.json", ROOT / "normalized_gold_v1/real_dev_test_split.json"]


def metrics(results: dict) -> dict:
    o = results["overall"]
    out = {"name_f1": o["name_f1"], "name_precision": o["name_precision"], "name_recall": o["name_recall"]}
    if o.get("safety"):
        out["wrong_drug"] = o["safety"]["wrong_real_drug_per_predicted_line"]
    return out


def rescore(job: tuple[str, bool, bool]) -> tuple[str, str, str]:
    rel, with_ci, write = job
    stored = json.loads((ROOT / rel).read_text())
    cfg = stored["config"]
    inp = ROOT / cfg["input"]
    if not inp.is_file():
        return rel, "skip", f"input not released: {cfg['input']}"
    reps = cfg.get("bootstrap_repetitions", 1000) if (with_ci or write) else 1
    safety = (stored["overall"].get("safety") or {}).get("lexicon")
    for split_file in SPLITS if cfg.get("split") else [None]:
        with tempfile.TemporaryDirectory() as tmp:
            if write:
                tmp = str((ROOT / rel).parent)
            cmd = [sys.executable, str(ROOT / "evaluate_real_fields_from_fulltext.py"), "--input", str(inp),
                   "--outdir", tmp, "--annotations", str(ROOT / cfg["annotations"]),
                   "--name-match", cfg.get("name_match", "strict"),
                   "--name-cer-threshold", str(cfg.get("name_cer_threshold", 0.7)),
                   "--bootstrap", str(reps), "--seed", str(cfg.get("bootstrap_seed", 42))]
            if cfg.get("gold_from_annotations"):
                cmd.append("--gold-from-annotations")
            if cfg.get("split"):
                cmd += ["--split-file", str(split_file), "--split", cfg["split"]]
            if safety:
                cmd += ["--safety-lexicon", str(ROOT / safety)]
            run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if run.returncode:
                return rel, "error", run.stderr.strip().splitlines()[-1] if run.stderr.strip() else "failed"
            new = json.loads((Path(tmp) / "results.json").read_text())
            if write and new["counts"]["images"] != stored["counts"]["images"]:
                (ROOT / rel).write_text(json.dumps(stored, indent=1))  # wrong split file: put the record back
        if new["counts"]["images"] != stored["counts"]["images"]:
            continue  # recorded with the other split file
        a, b = metrics(stored), metrics(new)
        bad = [f"{k} {a[k]:.4f}->{b.get(k, float('nan')):.4f}" for k in a if abs(a[k] - b.get(k, -1)) > 1e-9]
        if (with_ci or write) and reps > 1:
            ca, cb = stored["bootstrap_95_ci"]["name_f1"], new["bootstrap_95_ci"]["name_f1"]
            if any(abs(x - y) > 1e-9 for x, y in zip(ca, cb)):
                bad.append(f"ci {ca}->{cb}")
        return rel, ("ok" if not bad else "MISMATCH"), f"F1 {100 * b['name_f1']:.2f}" + ("" if not bad else " | " + "; ".join(bad))
    return rel, "MISMATCH", "page count differs under every split file"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="substring filter on the results.json path")
    ap.add_argument("--ci", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "outputs").rglob("results.json") if args.only in str(p))
    counts = {"ok": 0, "MISMATCH": 0, "skip": 0, "error": 0}
    with ProcessPoolExecutor(args.workers) as pool:
        for rel, status, note in pool.map(rescore, [(f, args.ci, args.write) for f in files]):
            counts[status] += 1
            if status != "ok":
                print(f"{status:8s} {rel}  {note}")
    print(json.dumps(counts))
    sys.exit(1 if counts["MISMATCH"] or counts["error"] else 0)


if __name__ == "__main__":
    main()
