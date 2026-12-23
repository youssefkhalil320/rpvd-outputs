#!/usr/bin/env python3
"""Clinical-context knowledge for prescription-level (joint) decisions.

Every drug-list name is linked to eg-drugs products (same brand part) and gets
  * an indication vector: TF-IDF over the English indication summaries (uses_summary_en) of its products,
  * its active ingredients.
coherence(name, others) = max cosine similarity between the name's indication vector and those of the other
drugs chosen on the same page (0 when no indication data). Drugs prescribed together usually treat related
conditions (e.g. antibiotic + antipyretic + probiotic), so an implausible candidate gets low coherence.
Also train co-prescription: PMI of ingredient pairs on train gold pages (no dev/test labels used).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

from build_drug_lexicon import brand_part, ingredients
from evaluate_real_fields_from_fulltext import name_key

STOP = set("the a an of and or to for in on with by is are be as at from this that these those it its your you "
           "used use uses due other such may can symptoms temporarily relieves treatment treat treating help helps "
           "caused associated including include".split())


class DrugContext:
    def __init__(self, eg_csv: Path = Path("data/external/eg-drugs/eg_drugs.csv"),
                 annotations: Path = Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
                 split_file: Path = Path("normalized_gold_v1/real_train_dev_test_split_v2.json")):
        frame = pd.read_csv(eg_csv)
        texts, actives = defaultdict(list), defaultdict(set)
        for name, active, uses in zip(frame["name"], frame["active"], frame["uses_summary_en"]):
            key = name_key(brand_part(name))
            if not key:
                continue
            if isinstance(uses, str):
                texts[key].append(uses)
            for ing in ingredients(active):
                actives[key].add(ing)
        docs = {k: Counter(w for t in v for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOP) for k, v in texts.items()}
        df = Counter(w for d in docs.values() for w in d)
        n = len(docs)
        self.vec = {}
        for k, d in docs.items():
            v = {w: (1 + math.log(c)) * math.log(n / df[w]) for w, c in d.items() if df[w] >= 3}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vec[k] = {w: x / norm for w, x in v.items()}
        self.actives = dict(actives)
        # ingredient co-prescription PMI on train gold pages
        split = json.loads(split_file.read_text())
        train = set(split["train"])
        pair, single, pages = Counter(), Counter(), 0
        for item in json.loads(annotations.read_text()):
            if Path(item["image_filename"]).stem not in train:
                continue
            ings = set()
            for m in item.get("medications") or []:
                ings |= self.actives.get(name_key(m.get("medication_name") or ""), set())
            if not ings:
                continue
            pages += 1
            single.update(ings)
            pair.update(frozenset((a, b)) for a in ings for b in ings if a < b)
        self.pmi = {p: math.log(c * pages / (single[min(p)] * single[max(p)])) for p, c in pair.items() if c >= 2}

    def has_info(self, name: str) -> bool:
        return name_key(name) in self.vec

    @lru_cache(maxsize=200000)
    def sim(self, a: str, b: str) -> float:
        va, vb = self.vec.get(name_key(a)), self.vec.get(name_key(b))
        if not va or not vb or name_key(a) == name_key(b):
            return 0.0
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(x * vb.get(w, 0.0) for w, x in va.items())

    def coherence(self, name: str, others: list[str]) -> float:
        return max((self.sim(name, o) for o in others), default=0.0)

    def copmi(self, name: str, others: list[str]) -> float:
        ia = self.actives.get(name_key(name), set())
        best = 0.0
        for o in others:
            for x in ia:
                for y in self.actives.get(name_key(o), set()):
                    best = max(best, self.pmi.get(frozenset((x, y)), 0.0))
        return best
