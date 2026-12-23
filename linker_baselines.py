#!/usr/bin/env python3
"""J6: entity-linking normalisers instead of edit-distance search, one greedy reading (PREREGISTRATION_J456.md).

Each post-processed line's leading 1-3 words are embedded and matched to list v3 by cosine; the best (entry, prefix) replaces
the prefix when its similarity >= threshold (chosen on dev). Methods: levenshtein, char_ngram, sapbert, sapbert_xlmr.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate_real_fields_from_fulltext import clean_pred_line
from fair_compare import evaluate, write
from postprocess_predictions import load_lexicon, merge_fragments, strip_leading_markers

LEXICON = Path("data/drug_lexicon_v3_train.txt")
MODELS = {"sapbert": "outputs/final_gaps/sapbert/sapbert", "sapbert_xlmr": "outputs/final_gaps/sapbert/sapbert_xlmr"}


def nearest(method: str, queries: list[str], entries: list[str]) -> list[tuple[str, float]]:
    if method == "levenshtein":
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein
        return [(e, 1 - d) for e, d, _ in (process.extractOne(q, entries, scorer=Levenshtein.normalized_distance) for q in queries)]
    if method == "char_ngram":
        import scipy.sparse as sp
        grams = lambda t: Counter(f" {t} "[i:i + n] for n in (2, 3, 4) for i in range(len(t) + 3 - n))
        docs = [grams(e) for e in entries]
        df = Counter(g for d in docs for g in d)
        vocab = {g: i for i, g in enumerate(df)}
        idf = {g: np.log((1 + len(docs)) / (1 + c)) + 1 for g, c in df.items()}

        def matrix(ds):
            r, c, v = [], [], []
            for i, d in enumerate(ds):
                w = {g: n * idf[g] for g, n in d.items() if g in vocab}
                norm = np.sqrt(sum(x * x for x in w.values())) or 1.0
                for g, x in w.items():
                    r.append(i); c.append(vocab[g]); v.append(x / norm)
            return sp.csr_matrix((v, (r, c)), shape=(len(ds), len(vocab)))
        E, out = matrix(docs).T.tocsr(), []
        Q = matrix([grams(q) for q in queries])
        for i in range(0, len(queries), 500):
            S = (Q[i:i + 500] @ E).toarray()
            out += [(entries[j], float(S[k, j])) for k, j in enumerate(S.argmax(1))]
        return out
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(MODELS[method]), AutoModel.from_pretrained(MODELS[method]).cuda().eval()

    def embed(texts):
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), 512):
                x = tok([t.lower() for t in texts[i:i + 512]], padding=True, truncation=True, max_length=32, return_tensors="pt").to("cuda")
                out.append(torch.nn.functional.normalize(model(**x).last_hidden_state[:, 0], dim=-1))
        return torch.cat(out)
    best = (embed(queries) @ embed(entries).T).max(1)
    return [(entries[j], float(v)) for v, j in zip(best.values.tolist(), best.indices.tolist())]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", required=True, help="outputs/fair_compare/<reader>/{dev,test}_raw.jsonl")
    parser.add_argument("--method", choices=("levenshtein", "char_ngram", "sapbert", "sapbert_xlmr"), required=True)
    args = parser.parse_args()
    out = Path("outputs/final_gaps/linker") / f"{args.reader}__{args.method}"; out.mkdir(parents=True, exist_ok=True)
    pages, queries = {}, set()
    for split in ("dev", "test"):
        rows = [json.loads(l) for l in (Path("outputs/fair_compare") / args.reader / f"{split}_raw.jsonl").read_text().splitlines()]
        for r in rows:
            lines = [strip_leading_markers(l) for l in r["full_text"]]
            r["items"] = [i["text"] for i in merge_fragments([l for l in lines if l], Counter())]
            for t in r["items"]:
                w = clean_pred_line(t).split()
                queries |= {" ".join(w[:k]) for k in range(1, min(3, len(w)) + 1)}
        pages[split] = rows
    queries = sorted(queries)
    link = dict(zip(queries, nearest(args.method, queries, load_lexicon(LEXICON))))

    def apply(rows, threshold):
        new = []
        for r in rows:
            text = []
            for t in r["items"]:
                w = clean_pred_line(t).split()
                options = [(link[" ".join(w[:k])][1], k) for k in range(1, min(3, len(w)) + 1)]
                score, k = max(options) if options else (-1, 0)
                text.append(" ".join([link[" ".join(w[:k])][0]] + w[k:]) if score >= threshold else t)
            new.append({**{x: r[x] for x in ("key", "image_filename", "gold_medications")}, "full_text": text})
        return new
    grid = {t: evaluate(write(apply(pages["dev"], t), out / "dev.jsonl"), "dev", out / "dev_eval", 1)
            for t in np.round(np.arange(0.3, 1.0, 0.05), 2).tolist()}
    best = max(grid, key=lambda t: grid[t]["f1"])
    test = evaluate(write(apply(pages["test"], best), out / "test.jsonl"), "test", out / "test_eval", 1000)
    (out / "result.json").write_text(json.dumps({"threshold": best, "dev": grid[best], "test": test, "dev_grid": grid}, indent=1))
    print(args.reader, args.method, "threshold", best, "dev", round(100 * grid[best]["f1"], 2), "test", {k: v for k, v in test.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
