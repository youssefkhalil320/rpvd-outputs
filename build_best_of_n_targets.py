#!/usr/bin/env python3
"""Best-of-N training targets: per training image, keep the highest-reward answer among greedy + N samples.

The reward is rl_reward.image_reward (search pipeline, canonical matching). Writes JSONL rows
{key, full_text, reward, greedy_reward, source} for train_qwen3vl_2b_fulltext.py --real-targets-jsonl.
Images where no answer parses are skipped (they keep no target).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from postprocess_predictions import load_lexicon
from qwen3vl_extract_synthpres import extract_fulltext_object
from rl_reward import image_reward, set_name_match


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path, default=Path("data/drug_lexicon_v2_train.txt"))
    parser.add_argument("--snap-threshold", type=float, default=0.4)
    parser.add_argument("--name-match", default="canonical")
    args = parser.parse_args()
    set_name_match(args.name_match)
    lexicon = load_lexicon(args.lexicon)
    kept, greedy_rewards, best_rewards, improved = [], [], [], 0
    for line in args.samples.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        candidates = [("greedy", row["greedy"])] + [(f"sample{i}", s) for i, s in enumerate(row["samples"])]
        scored = []
        for source, text in candidates:
            reward = image_reward(text, row["gold_medications"], lexicon, args.snap_threshold)
            if reward.valid:
                scored.append((reward.total, source, text))
        if not scored:
            continue
        greedy = next((r for r, s, _ in scored if s == "greedy"), 0.0)
        best_reward, source, text = max(scored, key=lambda x: (x[0], x[1] == "greedy"))
        lines = [m["full_text"] for m in extract_fulltext_object(text)["medicines"]]
        kept.append({"key": row["key"], "full_text": lines, "reward": best_reward,
                     "greedy_reward": greedy, "source": source})
        greedy_rewards.append(greedy)
        best_rewards.append(best_reward)
        improved += source != "greedy"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept), encoding="utf-8")
    print(f"{len(kept)} targets -> {args.output}; mean reward greedy {statistics.mean(greedy_rewards):.3f} "
          f"best {statistics.mean(best_rewards):.3f}; sample beat greedy on {improved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
