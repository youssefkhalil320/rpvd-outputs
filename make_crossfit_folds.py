#!/usr/bin/env python3
"""Two cross-fitting folds of the v2 train split, for out-of-fold model answers on train pages.

Train pages are grouped like the v2 split (near-duplicate photo dHash <= 20, or gold drug-name sets with
Jaccard >= 0.6 and >= 2 drugs each), and whole groups are assigned to half A or B at random. Fold k's file
has train = one half, dev = the v2 dev split, test = the other half (the pages that fold's model will
read). Used to build verifier training data from realistic misreads (a model never reads its own training pages).
"""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from make_real_split_v2 import dhash, norm

split = json.loads(Path("normalized_gold_v1/real_train_dev_test_split_v2.json").read_text())
items = {Path(a["image_filename"]).stem: a for a in json.loads(Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
train = sorted(split["train"])
with ProcessPoolExecutor(16) as ex:
    hashes = dict(zip(train, ex.map(dhash, [f"images/{items[k]['image_filename']}" for k in train], chunksize=16)))
names = {k: {norm(m.get("medication_name")) for m in items[k].get("medications") or [] if m.get("medication_name")} for k in train}
parent = {k: k for k in train}
def find(k):
    while parent[k] != k:
        parent[k] = parent[parent[k]]; k = parent[k]
    return k
for i, a in enumerate(train):
    for b in train[i + 1:]:
        union = names[a] | names[b]
        jac = len(names[a] & names[b]) / len(union) if union else 0
        if bin(hashes[a] ^ hashes[b]).count("1") <= 20 or (len(names[a]) >= 2 and len(names[b]) >= 2 and jac >= 0.6):
            parent[find(a)] = find(b)
groups = {}
for k in train:
    groups.setdefault(find(k), []).append(k)
groups = sorted(groups.values())
random.Random(42).shuffle(groups)
halves = ([], [])
for g in groups:
    min(halves, key=len).extend(g)
for fold in (0, 1):
    out = {"train": sorted(halves[fold]), "dev": split["dev"], "test": sorted(halves[1 - fold]),
           "note": "crossfit fold: train = this half, test = the other half of v2 train (NOT the real test split)"}
    Path(f"normalized_gold_v1/crossfit_v1_fold{fold}.json").write_text(json.dumps(out, indent=0))
print("groups", len(groups), "halves", len(halves[0]), len(halves[1]))
