#!/usr/bin/env python3
"""Why the safety reward (wrong-drug + miss penalties) did not change GRPO: compare, within each page's group of sampled
answers, the standard reward with the safety reward. GRPO only uses within-group standardised advantages, so if the
two rewards rank (and space) the samples almost identically, the update is almost identical.
Uses the 8B RL dev samples (outputs/passk/8b_rl_dev_n128_s*.jsonl), groups of 8 as in training.
Also measures where wrong-real-drug lines come from: already a wrong real drug in the raw reading, or created by search."""
import glob, json, random, statistics
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import rl_reward
from rl_reward import image_reward
from postprocess_predictions import load_lexicon

rl_reward.set_name_match("canonical")
lex = load_lexicon(Path("data/drug_lexicon_v2_train.txt"))
rows = [json.loads(l) for f in sorted(glob.glob("outputs/passk/8b_rl_dev_n128_s*.jsonl")) for l in open(f)]
random.seed(0)
rho, adv_corr, flips, same_top, n_groups = [], [], [], 0, 0
delta_share = []
for r in rows:
    if not r["gold_medications"]:
        continue
    for g in range(4):  # four groups of 8 per page
        texts = r["samples"][g * 8:(g + 1) * 8]
        a = np.array([image_reward(t, r["gold_medications"], lex, 0.45).total for t in texts])
        b = np.array([image_reward(t, r["gold_medications"], lex, 0.45, 0.3, 0.2).total for t in texts])
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        n_groups += 1
        rho.append(spearmanr(a, b).correlation)
        za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
        adv_corr.append(float(np.corrcoef(za, zb)[0, 1]))
        flips.append(float(np.mean(np.sign(za) != np.sign(zb))))
        same_top += int(np.argmax(a) == np.argmax(b))
        delta_share.append(float(np.abs(za - zb).mean()))
print(f"groups with reward spread: {n_groups}")
print(f"within-group Spearman(standard, safety): median {statistics.median(rho):.3f}, mean {np.mean(rho):.3f}")
print(f"correlation of GRPO advantages: median {statistics.median(adv_corr):.3f}, mean {np.mean(adv_corr):.3f}")
print(f"samples whose advantage SIGN flips (pushed the other way): {100*np.mean(flips):.1f}%")
print(f"groups with the same best sample: {100*same_top/n_groups:.1f}%")
print(f"mean |advantage change| per sample: {np.mean(delta_share):.3f} (advantages have std 1)")
