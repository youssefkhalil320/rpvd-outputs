#!/usr/bin/env python3
"""Which gold drugs each system's slots cover (some slot names the drug exactly), compared with a reference system.

For every system: drugs newly covered vs the reference, drugs lost, net gain; then the union of the systems' new
coverage and how much of it is shared. Used on DEV to decide whether two coverage ideas are complementary before a
combined run (no test pages are read). Pre-registered rule: run the combination when every system has a positive net
gain and less than --max-shared of the smaller system's new drugs are also new for the other (complementary gains).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate_real_fields_from_fulltext as evaluator
from rl_reward import _golds, _match


def covered(path: Path, annotations) -> tuple[set, int]:
    out, total = set(), 0
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        page = json.loads(line)
        golds = _golds(annotations[page["key"]].get("medications") or [])
        total += len(golds)
        pairs, _, _ = _match(golds, [s["text"] for s in page["slots"]])
        out |= {(page["key"], g.index) for g, _, kind in pairs if kind == "EXACT"}
    return out, total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="slots file of the reference system")
    parser.add_argument("--systems", nargs="+", required=True, help="name=slots_file")
    parser.add_argument("--max-shared", type=float, default=0.5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    evaluator.NAME_MATCH = "canonical"
    annotations = {Path(a["image_filename"]).stem: a for a in json.loads(
        Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
    ref, total = covered(args.reference, annotations)
    report = {"gold_drugs": total, "reference_coverage": len(ref) / total, "systems": {}}
    new_sets, nets = {}, {}
    for spec in args.systems:
        name, path = spec.split("=", 1)
        cov, _ = covered(Path(path), annotations)
        new, lost = cov - ref, ref - cov
        new_sets[name], nets[name] = new, len(new) - len(lost)
        report["systems"][name] = {"coverage": len(cov) / total, "new": len(new), "lost": len(lost), "net": nets[name]}
    all_new = set().union(*new_sets.values())
    shared = set.intersection(*new_sets.values()) if len(new_sets) > 1 else set()
    smaller = min(len(s) for s in new_sets.values())
    shared_share = len(shared) / max(smaller, 1)
    pooled = ref.union(*new_sets.values())
    report["union"] = {"new_any": len(all_new), "shared_new": len(shared), "shared_share_of_smaller": shared_share,
                       "pooled_coverage_upper": len(pooled) / total,
                       "rule": f"all nets > 0 and shared share < {args.max_shared}",
                       "run_combination": all(n > 0 for n in nets.values()) and shared_share < args.max_shared}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
