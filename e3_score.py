#!/usr/bin/env python3
"""E3: score the pharmacist answer sheets with the system's own scorer and run every pre-registered analysis
(outputs/e3/PREREGISTRATION.md). Nothing here is tuned on the pharmacist data.

Inputs: answer_sheet_pharmacist_{A,B}.csv (page_code, line_no, medication_line, illegible, minutes_for_page, notes),
outputs/e3/private/key.json. Rows marked illegible are abstentions (not scored as predictions).
Analyses (all on the 100 sampled test pages):
  1 each pharmacist and their mean: name F1 / P / R, wrong-drug rate, raw and with search v2 (main system settings)
  2 systems on the same pages: main system (61.0), our 8B reader single reading, best zero-shot (Gemma-4-31B, search);
    their full-700 scores, to show the subsample is representative
  3 paired page-level bootstrap (10,000) pharmacist vs each system, F1 and wrong-drug rate
  4 inter-pharmacist agreement: A scored against B as reference and vice versa (same matching)
  5 share of the zero-shot -> pharmacist gap closed by the main system, with bootstrap CI
  6 abstention: pharmacist precision / recall operating point; main system precision at the pharmacist's recall
    (keep-probability threshold swept; model fit on dev as in the main system)
  7 drugs no main-system slot names exactly ("never read"): pharmacist miss rate there vs on covered drugs
  8 time per page (pharmacist sheets) vs gold-annotation time logged by the annotation tool
  9 disagreement audit sheet: 30 random pharmacist-vs-gold disagreements for blinded adjudication (gold unchanged)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_real_fields_from_fulltext as evaluator
from evaluate_real_fields_from_fulltext import NAME_NOISE, clean_pred_line, norm
from fair_compare import evaluate, searched, write
from rl_reward import _golds, _match
from search_v2 import Searcher

ANN = Path("normalized_gold_v1/merged_normalized_gold_annotations.json")
SPLIT = Path("normalized_gold_v1/real_train_dev_test_split_v2.json")
SEARCH_PARAMS = (0.05, 0.1, 0.5, 0)  # main reader's dev-chosen search v2 setting (fair_compare ours_8b_final_reader)
SYSTEMS = {
    "main_system_9readings": "outputs/cheap9/decide_vt/test_eval/per_medication.csv",
    "ours_8b_single_reading": "outputs/fair_compare/ours_8b_final_reader/test_search_eval/per_medication.csv",
    "zeroshot_gemma4_31b": "outputs/fair_compare/zs_gemma-4-31B-it/test_search_eval/per_medication.csv",
}


def read_sheet(path: Path, key: dict) -> tuple[dict, dict, dict]:
    lines, abstain, minutes = defaultdict(list), defaultdict(int), {}
    with path.open(newline="", encoding="utf-8-sig") as h:
        for row in csv.DictReader(h):
            code = (row.get("page_code") or "").strip().upper()
            if code not in key or not code.startswith("P"):
                continue
            k = key[code]
            lines.setdefault(k, lines[k])
            if (row.get("minutes_for_page") or "").strip():
                try:
                    minutes[k] = float(row["minutes_for_page"])
                except ValueError:
                    pass
            text = (row.get("medication_line") or "").strip()
            if (row.get("illegible") or "").strip().lower() in ("y", "yes", "1", "x", "true"):
                abstain[k] += 1
            elif text:
                lines[k].append(text)
    return lines, abstain, minutes


def to_rows(lines: dict, ann: dict, test: list[str]) -> list[dict]:
    return [{"key": k, "image_filename": ann[k]["image_filename"], "gold_medications": ann[k].get("medications") or [],
             "full_text": lines.get(k, [])} for k in test]


def per_image(path, keys):
    df = pd.read_csv(path)
    df = df[df["image_id"].isin(keys)].copy()
    paired = df["category"].isin(["EXACT", "FUZZY"])
    df["tp"] = df["name_exact"].astype(str) == "True"
    df["gold"] = df["category"] != "INS"
    df["pred"] = paired | (df["category"] == "INS")
    return df


def wrong_flags(df, drug_keys):
    def real(line):
        words = clean_pred_line(str(line)).split()
        return any("".join(words[:k]) in drug_keys for k in range(1, min(3, len(words)) + 1))
    return ((df["category"].eq("FUZZY") & ~df["tp"]) | df["category"].eq("INS")) & df["raw_prediction"].map(real)


def page_table(path, keys, drug_keys):
    df = per_image(path, keys)
    df["wrong"] = wrong_flags(df, drug_keys)
    t = df.groupby("image_id")[["tp", "gold", "pred", "wrong"]].sum()
    return t.reindex(sorted(keys), fill_value=0)


def metrics(t):
    tp, g, p, w = t["tp"].sum(), t["gold"].sum(), t["pred"].sum(), t["wrong"].sum()
    P, R = tp / max(p, 1), tp / max(g, 1)
    return {"f1": 2 * P * R / max(P + R, 1e-9), "precision": P, "recall": R, "wrong_drug_rate": w / max(p, 1),
            "lines": int(p), "gold": int(g)}


def boot(ta, tb, B=10000, seed=42):
    idx = np.random.default_rng(seed).integers(0, len(ta), (B, len(ta)))
    A, Bm = ta.values, tb.values  # columns tp, gold, pred, wrong

    def f1(M):
        tp, g, p = M[..., 0].sum(-1), M[..., 1].sum(-1), M[..., 2].sum(-1)
        P, R = tp / np.maximum(p, 1), tp / np.maximum(g, 1)
        return 2 * P * R / np.maximum(P + R, 1e-9)

    def wr(M):
        return M[..., 3].sum(-1) / np.maximum(M[..., 2].sum(-1), 1)
    out = {}
    for name, fn in (("f1", f1), ("wrong_drug_rate", wr)):
        d = fn(A[idx]) - fn(Bm[idx])
        d0 = float(fn(A[None])[0] - fn(Bm[None])[0])
        out[name] = {"diff_a_minus_b": d0, "ci": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                     "p": float(max(1 / B, min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))}
    return out


def name_of(line: str) -> str:
    words = clean_pred_line(line).split()
    kept = []
    for w in words[:3]:
        if any(ch.isdigit() for ch in w) or NAME_NOISE.fullmatch(w):
            break
        kept.append(w)
    return " ".join(kept) or (words[0] if words else "")


def agreement(la: dict, lb: dict, keys) -> dict:
    """A's lines scored against B's lines as the reference (names only, same matching as the scorer)."""
    tp = p = g = 0
    for k in keys:
        golds = _golds([{"medication_name": name_of(l)} for l in lb.get(k, [])])
        pairs, _, _ = _match(golds, la.get(k, []))
        tp += sum(kind == "EXACT" for _, _, kind in pairs)
        p += len([l for l in la.get(k, []) if l.strip()]); g += len(golds)
    P, R = tp / max(p, 1), tp / max(g, 1)
    return {"f1": 2 * P * R / max(P + R, 1e-9), "precision": P, "recall": R}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets", nargs="+", required=True, help="who=path, e.g. A=outputs/e3/returned/A.csv")
    ap.add_argument("--outdir", type=Path, default=Path("outputs/e3/results"))
    ap.add_argument("--key", type=Path, default=Path("outputs/e3/private/key.json"))
    args = ap.parse_args()
    evaluator.NAME_MATCH = "canonical"
    args.outdir.mkdir(parents=True, exist_ok=True)
    key = json.loads(args.key.read_text())
    sample = sorted(v for c, v in key.items() if c.startswith("P"))
    ann = {Path(a["image_filename"]).stem: a for a in json.loads(ANN.read_text())}
    test = json.loads(SPLIT.read_text())["test"]
    drug_keys = {l.replace(" ", "") for l in (norm(x) for x in Path("data/drug_lexicon_v2_external.txt").read_text(encoding="utf-8").splitlines()) if l}
    searcher = Searcher(Path("data/drug_lexicon_v3_train.txt"), Path("data/external/eg-drugs/eg_drugs.csv"), ANN, SPLIT)
    res = {"pages": len(sample), "search_params": SEARCH_PARAMS, "pharmacists": {}, "systems": {}, "paired": {}}
    tables, lines_by = {}, {}
    for spec in args.sheets:
        who, path = spec.split("=", 1)
        lines, abstain, minutes = read_sheet(Path(path), key)
        missing = [k for k in sample if k not in lines and k not in abstain]
        lines_by[who] = lines
        rows = to_rows(lines, ann, test)
        for variant, rr in (("raw", rows), ("search", searched(searcher, rows, SEARCH_PARAMS, False))):
            out = args.outdir / f"pharm_{who}_{variant}"
            out.mkdir(parents=True, exist_ok=True)
            evaluate(write(rr, out / "test.jsonl"), "test", out / "eval", 1)
            tables[(who, variant)] = page_table(out / "eval/per_medication.csv", sample, drug_keys)
        res["pharmacists"][who] = {
            "raw": metrics(tables[(who, "raw")]), "search": metrics(tables[(who, "search")]),
            "pages_missing": len(missing), "abstained_lines": int(sum(abstain.values())),
            "abstention_share": sum(abstain.values()) / max(sum(abstain.values()) + sum(len(v) for v in lines.values()), 1),
            "minutes_per_page_median": statistics.median(minutes.values()) if minutes else None}
    whos = [s.split("=", 1)[0] for s in args.sheets]
    if len(whos) > 1:
        mean_t = sum(tables[(w, "raw")] for w in whos) / len(whos)
        res["pharmacists"]["mean"] = {"raw": metrics(mean_t)}
        res["agreement"] = {f"{a}_vs_{b}": agreement(lines_by[a], lines_by[b], sample) for a in whos for b in whos if a != b}
    for name, path in SYSTEMS.items():
        t = page_table(path, sample, drug_keys)
        full = page_table(path, test, drug_keys)
        tables[(name, "sys")] = t
        res["systems"][name] = {"subsample": metrics(t), "full_700": metrics(full)}
    for w in whos:
        for name in SYSTEMS:
            res["paired"][f"pharm_{w}_vs_{name}"] = boot(tables[(w, "raw")], tables[(name, "sys")])
    # 5: gap closed = (main - zeroshot) / (pharmacist - zeroshot), bootstrap over pages
    rng = np.random.default_rng(7)
    ref = sum(tables[(w, "raw")] for w in whos) / len(whos)
    Z, M, H = tables[("zeroshot_gemma4_31b", "sys")].values, tables[("main_system_9readings", "sys")].values, ref.values
    f1 = lambda X: (lambda tp, g, p: 2 * (tp / max(p, 1)) * (tp / max(g, 1)) / max(tp / max(p, 1) + tp / max(g, 1), 1e-9))(X[:, 0].sum(), X[:, 1].sum(), X[:, 2].sum())
    gaps = []
    for _ in range(10000):
        i = rng.integers(0, len(Z), len(Z))
        den = f1(H[i]) - f1(Z[i])
        if abs(den) > 1e-6:
            gaps.append((f1(M[i]) - f1(Z[i])) / den)
    res["gap_closed"] = {"point": (f1(M) - f1(Z)) / max(f1(H) - f1(Z), 1e-9) if f1(H) != f1(Z) else None,
                         "ci": [float(np.quantile(gaps, .025)), float(np.quantile(gaps, .975))] if gaps else None}
    # 6: main system precision at the pharmacist's recall (keep-probability sweep; model fit on dev)
    try:
        from decide_plus import page_lines
        from slot_decide import BASE, VERIFIER, features, fit, predict
        from slot_vote import page_score
        load = lambda p: [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]
        dev, tst = load("outputs/cheap9/dev_slots_vt.jsonl"), load("outputs/cheap9/test_slots_vt.jsonl")
        width = len(BASE) + 3 + len(VERIFIER)
        X = lambda pages: [np.array([features(s, True) for s in p["slots"]]).reshape(-1, width) for p in pages]
        m = fit(np.vstack(X(dev)), np.concatenate([[s["label"] for s in p["slots"]] for p in dev]).astype(float))
        settings = json.loads(Path("outputs/cheap9/decide_vt/result.json").read_text())
        sw = settings.get("switch")
        tst = [p for p in tst if p["key"] in set(sample)]
        probs = [predict(m, x) for x in X(tst)]
        curve = []
        for tau in np.arange(0.02, 0.98, 0.02):
            tp = p_ = g = 0
            for page, pk in zip(tst, probs):
                a, b, c = page_score(_golds(ann[page["key"]].get("medications") or []),
                                     page_lines(page, pk, None, {"tau": tau, "switch": sw, "delta": None, "c": None}))
                tp += a; p_ += b; g += c
            curve.append({"tau": float(tau), "precision": tp / max(p_, 1), "recall": tp / max(g, 1)})
        res["system_pr_curve_subsample"] = curve
        for w in whos:
            r_h = res["pharmacists"][w]["raw"]["recall"]
            ok = [c for c in curve if c["recall"] >= r_h]
            res["pharmacists"][w]["system_precision_at_pharmacist_recall"] = max((c["precision"] for c in ok), default=None)
    except Exception as e:  # noqa: BLE001
        res["system_pr_curve_error"] = repr(e)
    # 7: never-read drugs
    from coverage_overlap import covered
    cov, _ = covered(Path("outputs/cheap9/test_slots_vt.jsonl"), ann)
    for w in whos:
        df = per_image(args.outdir / f"pharm_{w}_raw/eval/per_medication.csv", sample)
        gold = df[df["gold"]].copy()
        gold["covered"] = [(k, int(i)) in cov for k, i in zip(gold["image_id"], gold["gold_index"])]
        res["pharmacists"][w]["miss_rate_on_never_read"] = float(1 - gold[~gold["covered"]]["tp"].mean()) if (~gold["covered"]).any() else None
        res["pharmacists"][w]["miss_rate_on_covered"] = float(1 - gold[gold["covered"]]["tp"].mean())
        res["pharmacists"][w]["never_read_drugs"] = int((~gold["covered"]).sum())
    # 8: gold-annotation time logged by the tool on these pages
    secs = [ann[k]["timing"]["elapsed_seconds"] for k in sample if (ann[k].get("timing") or {}).get("elapsed_seconds")]
    res["gold_annotation_minutes_median"] = statistics.median(secs) / 60 if secs else None
    # 9: disagreement audit sheet (blinded: which side is gold is hidden)
    audit = []
    for w in whos:
        df = per_image(args.outdir / f"pharm_{w}_raw/eval/per_medication.csv", sample)
        dis = df[df["category"].isin(["FUZZY", "OM"]) | (df["category"].eq("EXACT") & ~df["tp"])]
        for _, r in dis.iterrows():
            audit.append({"pharmacist": w, "image_id": r["image_id"], "x": str(r["gold_medication_name"]),
                          "y": str(r["raw_prediction"]) if isinstance(r["raw_prediction"], str) else "(not listed)"})
    random.Random(2027).shuffle(audit)
    with (args.outdir / "audit_sheet_blinded.csv").open("w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["case", "page_code", "reading_1", "reading_2", "which_is_written (1/2/both/neither)"])
        inv = {v: c for c, v in key.items()}
        hidden = []
        for i, a in enumerate(audit[:30], 1):
            flip = random.Random(i).random() < 0.5
            r1, r2 = (a["y"], a["x"]) if flip else (a["x"], a["y"])
            wr.writerow([i, inv[a["image_id"]], r1, r2, ""])
            hidden.append({"case": i, "gold_is": 2 if flip else 1, **a})
    (args.outdir / "audit_key_private.json").write_text(json.dumps(hidden, indent=1))
    (args.outdir / "e3_results.json").write_text(json.dumps(res, indent=1, default=float))
    show = {k: v for k, v in res.items() if k != "system_pr_curve_subsample"}
    print(json.dumps(show, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
