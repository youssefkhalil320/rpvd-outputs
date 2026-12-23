"""Per-page tables and the shared page bootstrap (10,000 resamples, seed 42)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import evaluate_real_fields_from_fulltext as ev
from evaluate_real_fields_from_fulltext import name_key, norm
from wrongdrug_paired import page_counts
ev.NAME_MATCH = "canonical"
O = Path("outputs/final_gaps"); O.mkdir(exist_ok=True)
DK = {l.replace(" ", "") for l in (norm(x) for x in Path("data/drug_lexicon_v2_external.txt").read_text().splitlines()) if l}
S2 = json.load(open("normalized_gold_v1/real_train_dev_test_split_v2.json")); TEST = sorted(S2["test"])
IDX = np.random.default_rng(42).integers(0, 700, (10000, 700))
P, FC, GP = "outputs/paper/pipeline/", "outputs/fair_compare/", "outputs/generality/pipeline/"

def table(path):
    df = pd.read_csv(path); paired = df["category"].isin(["EXACT", "FUZZY"])
    df["tp"] = df["name_exact"].astype(str) == "True"; df["gold"] = df["category"] != "INS"; df["pred"] = paired | (df["category"] == "INS")
    t = df.groupby("image_id")[["tp", "gold", "pred"]].sum().reindex(TEST, fill_value=0).values.astype(float)
    w = page_counts(Path(path), DK)
    return np.column_stack([t, [w.get(k, (0, 0))[0] for k in TEST]])
def stats(M):  # tp gold pred wrong, summed on the last-but-one axis
    tp, g, p, w = (M[..., i].sum(-1) for i in range(4)); 
    return 200 * tp / np.maximum(p + g, 1), 100 * w / np.maximum(p, 1)

