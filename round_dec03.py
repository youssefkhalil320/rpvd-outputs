#!/usr/bin/env python3
"""Harness + step driver for the Dec-3 improvement round (outputs/round_dec03/PREREGISTRATION.md).

A configuration = which verifier probabilities (v1 | s3), whether they are averaged with the crop verifier (S4),
forced-choice features (S2) and the gated raw-spelling escape (S1). Every configuration is scored identically:
slot_decide's 5-fold page CV (same folds, seed 0; tau / switch / escape grid chosen on the training folds only),
out-of-fold dev lines -> evaluator --split dev -> paired page bootstrap vs the incumbent (F1 and wrong-drug).

Steps (each a slurm job chained by dependencies; state in outputs/round_dec03/state.json):
  python round_dec03.py baseline | step S1 | step S2 | step S3 | step S4 | final
"""
from __future__ import annotations

import glob
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_real_fields_from_fulltext as ev
import slot_decide as sd
from evaluate_real_fields_from_fulltext import clean_pred_line, name_key, norm
from rl_reward import _golds
from slot_vote import Slot, slot_label

ev.NAME_MATCH = "canonical"
OUT = Path("outputs/round_dec03")
STATE = OUT / "state.json"
ANN = {Path(a["image_filename"]).stem: a for a in json.loads(Path("normalized_gold_v1/merged_normalized_gold_annotations.json").read_text())}
SAFETY = {l.replace(" ", "") for l in (norm(x) for x in Path("data/drug_lexicon_v2_external.txt").read_text().splitlines()) if l}
N_ITEMS = {"dev": 3140, "test": 7193}
GRID = [(n, d) for n in (6, 7, 8, 9) for d in (0.15, 0.2, 0.3)]
EVAL = ["--gold-from-annotations", "--name-match", "canonical", "--safety-lexicon", "data/drug_lexicon_v2_external.txt",
        "--synth-data-dir", "data/SynthPresMerged", "--split-file", "normalized_gold_v1/real_train_dev_test_split_v2.json"]
load = lambda p: [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]
dump = lambda p, rows: Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# ------------------------------------------------------------------ verifier probabilities -> slots
def probs_files(verifier, split):
    if verifier == "v1":
        return sorted(glob.glob(f"outputs/cheap9/verifier/{split}_s*.jsonl"))
    return sorted(glob.glob(f"{OUT}/s3_verifier/infer/items_{split}_part*_verifier.jsonl"))


def complete(files, split):
    n = sum(len(load(f)) for f in files)
    if n != N_ITEMS[split]:
        raise SystemExit(f"incomplete verifier outputs for {split}: {n}/{N_ITEMS[split]} items in {files}")
    return files


def prepare(cfg, split, name):
    files = complete(probs_files(cfg["verifier"], split), split)
    if cfg.get("crop_avg"):
        crop = {(r["key"], r["slot"]): r for f in complete(sorted(glob.glob(f"{OUT}/s4_crop/crop_items_{split}_part*_verifier.jsonl")), split) for r in load(f)}
        rows = []
        for f in files:
            for r in load(f):
                c = crop[(r["key"], r["slot"])]
                assert c["options"] == r["options"], (r["key"], r["slot"])
                rows.append(dict(r, probs=[round(0.5 * a + 0.5 * b, 6) for a, b in zip(r["probs"], c["probs"])]))
        (OUT / "probs").mkdir(parents=True, exist_ok=True)
        files = [str(OUT / "probs" / f"{name}_{split}.jsonl")]
        dump(files[0], rows)
    (OUT / "slots").mkdir(parents=True, exist_ok=True)
    merged = OUT / "slots" / f"{name}_{split}.jsonl"
    log = subprocess.run([sys.executable, "verify_slots.py", "merge", "--slots", f"outputs/cheap9/{split}_slots_vt.jsonl",
                          "--verifier-outputs", *files, "--output", str(merged)], check=True, capture_output=True, text=True).stdout
    assert "merged; 0 slots without" in log, log
    pages = load(merged)
    if cfg.get("fc"):
        add_forced_choice(pages, files)
    return pages


def add_forced_choice(pages, files):
    """S2: forced-choice probabilities from the per-option verifier probs (NONE removed, renormalised)."""
    probs = {(r["key"], r["slot"]): r for f in files for r in load(f)}
    for p in pages:
        for i, s in enumerate(p["slots"]):
            r = probs[(p["key"], i)]
            opts = [(o, pr) for o, pr in zip(r["options"], r["probs"]) if o != "NONE"]
            z = sum(pr for _, pr in opts) or 1e-9
            best_p = max((pr for _, pr in opts), default=0.0)
            s["features"]["fc_top"] = best_p / z
            s["features"]["fc_slot"] = sum(pr for o, pr in opts if name_key(o) == name_key(s["name"])) / z


# ------------------------------------------------------------------ S1 escape
def relabel(page):
    golds = _golds(ANN[page["key"]].get("medications") or [])
    for s in page["slots"]:
        s["label"] = slot_label(Slot(name=s["name"], text=s["text"], features=s["features"]), golds)


def raw_escape(pages, n_min, d_min):
    """A slot whose most common raw line is repeated by >= n_min readings and whose list distance is > d_min keeps
    that raw line instead of the list name. Adds feature 'escaped'; labels are recomputed for the new text."""
    out = []
    for p in pages:
        q = json.loads(json.dumps(p))
        for s in q["slots"]:
            s["features"]["escaped"] = 0.0
            raws = Counter(" ".join(clean_pred_line(x).split()) for x in s.get("raw_lines", []))
            if raws:
                top, n = raws.most_common(1)[0]
                if top and n >= n_min and s["features"]["snapped"] and s["features"]["dist"] > d_min:
                    s["text"] = s["name"] = top
                    s["features"]["escaped"] = 1.0
        relabel(q)
        out.append(q)
    return out


def extra_features(cfg):
    return (["escaped"] if cfg.get("escape") else []) + (["fc_top", "fc_slot"] if cfg.get("fc") else [])


# ------------------------------------------------------------------ CV and refit (identical to slot_decide.main)
def design(pages, cfg):
    sd.EXTRA[:] = extra_features(cfg)
    width = len(sd.features(pages[0]["slots"][0], True))
    X = [np.array([sd.features(s, True) for s in p["slots"]]).reshape(-1, width) for p in pages]
    y = [np.array([s["label"] for s in p["slots"]], dtype=float) for p in pages]
    return X, y


def cv_plain(pages, cfg):
    X, y = design(pages, cfg)
    folds = np.arange(len(pages)) % 5
    np.random.default_rng(0).shuffle(folds)
    oof = {}
    for f in range(5):
        tr = [i for i in range(len(pages)) if folds[i] != f]
        model = sd.fit(np.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        tau, switch, score = sd.choose([pages[i] for i in tr], [sd.predict(model, X[i]) for i in tr], ANN, True)
        for i in range(len(pages)):
            if folds[i] == f:
                oof[i] = (sd.predict(model, X[i]), tau, switch, score)
    return folds, oof


def cv(pages, cfg):
    """Returns (pages used for each dev page, out-of-fold decisions, per-fold escape choices)."""
    if not cfg.get("escape"):
        folds, oof = cv_plain(pages, cfg)
        return pages, oof, None
    runs = {g: raw_escape(pages, *g) for g in GRID}
    res = {g: cv_plain(runs[g], cfg) for g in GRID}
    folds = res[GRID[0]][0]
    final, oof, picks = [None] * len(pages), {}, []
    for f in range(5):
        best = max(GRID, key=lambda g: next(v[3] for i, v in res[g][1].items() if folds[i] == f))
        picks.append(best)
        for i in range(len(pages)):
            if folds[i] == f:
                oof[i], final[i] = res[best][1][i], runs[best][i]
    return final, oof, picks


def refit_predict(dev, test, cfg):
    """Refit on all of dev (escape setting chosen on all of dev), apply once to test."""
    grid = GRID if cfg.get("escape") else [None]
    best = None
    for g in grid:
        d = raw_escape(dev, *g) if g else dev
        X, y = design(d, cfg)
        model = sd.fit(np.vstack(X), np.concatenate(y))
        tau, switch, score = sd.choose(d, [sd.predict(model, x) for x in X], ANN, True)
        if best is None or score > best[0]:
            best = (score, g, model, tau, switch)
    score, g, model, tau, switch = best
    t = raw_escape(test, *g) if g else test
    lines = []
    for p in t:
        X, _ = design([p], cfg)
        lines.append(sd.page_lines(p, sd.predict(model, X[0]), tau, switch))
    return t, lines, {"escape": g, "tau": tau, "switch": switch, "dev_refit_f1": score}


# ------------------------------------------------------------------ scoring
def write_and_eval(od, pages, lines, split, bootstrap=0):
    od.mkdir(parents=True, exist_ok=True)
    dump(od / f"{split}_pred.jsonl", [{"key": p["key"], "image_filename": p["image_filename"], "gold_medications": p["gold_medications"],
                                       "full_text": l, "error": ""} for p, l in zip(pages, lines)])
    args = [sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(od / f"{split}_pred.jsonl"),
            "--outdir", str(od / f"{split}_eval"), *EVAL, "--split", split] + (["--bootstrap", str(bootstrap)] if bootstrap else [])
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    o = json.loads((od / f"{split}_eval/results.json").read_text())["overall"]
    return {"f1": round(100 * o["name_f1"], 2), "precision": round(100 * o["name_precision"], 2), "recall": round(100 * o["name_recall"], 2),
            "wrong_drug": round(100 * o["safety"]["wrong_real_drug_per_predicted_line"], 2)}


def page_stats(path):
    d = pd.read_csv(path)
    real = d.raw_prediction.map(lambda line: any("".join(clean_pred_line(str(line)).split()[:k]) in SAFETY for k in (1, 2, 3)))
    d["wrong"] = (((d.category == "FUZZY") & ~d.name_exact.astype(bool)) | (d.category == "INS")) & real
    d["tp"] = d.category == "EXACT"; d["pred"] = d.category.isin(["EXACT", "FUZZY", "INS"]); d["gold"] = d.category != "INS"
    return d.groupby("image_id")[["tp", "pred", "gold", "wrong"]].sum()


def paired(a_path, b_path, n=10000, seed=42):
    """b (variant) minus a (incumbent), page bootstrap, one-sided p values as pre-registered."""
    a, b = page_stats(a_path), page_stats(b_path)
    keys = a.index.intersection(b.index); a, b = a.loc[keys], b.loc[keys]
    idx = np.random.default_rng(seed).integers(0, len(keys), (n, len(keys)))
    f1 = lambda t: 2 * t.tp.values[idx].sum(1) / (t.pred.values[idx].sum(1) + t.gold.values[idx].sum(1))
    wd = lambda t: t.wrong.values[idx].sum(1) / np.maximum(t.pred.values[idx].sum(1), 1)
    df1, dwd = 100 * (f1(b) - f1(a)), 100 * (wd(b) - wd(a))
    pf = lambda t: 2 * t.tp.sum() / (t.pred.sum() + t.gold.sum())
    pw = lambda t: t.wrong.sum() / t.pred.sum()
    return {"d_f1": round(float(100 * (pf(b) - pf(a))), 2), "d_f1_ci": [round(float(np.percentile(df1, q)), 2) for q in (2.5, 97.5)],
            "p_f1_not_better": round(float((df1 <= 0).mean()), 4),
            "d_wrong": round(float(100 * (pw(b) - pw(a))), 2), "d_wrong_ci": [round(float(np.percentile(dwd, q)), 2) for q in (2.5, 97.5)],
            "p_wrong_not_increased": round(float((dwd <= 0).mean()), 4)}


def accept(c):
    """Pre-registered rule: dF1 >= +0.3 with P(dF1 <= 0) <= .10, and wrong-drug not significantly up
    (P(dwrong <= 0) <= .05 means a significant increase) and not up by more than 1.0 point."""
    return bool(c["d_f1"] >= 0.3 and c["p_f1_not_better"] <= 0.10 and not (c["p_wrong_not_increased"] <= 0.05) and c["d_wrong"] <= 1.0)


def score_dev(name, cfg, incumbent_csv):
    pages = prepare(cfg, "dev", name)
    final, oof, picks = cv(pages, cfg)
    lines = [sd.page_lines(final[i], oof[i][0], oof[i][1], oof[i][2]) for i in range(len(final))]
    res = {"variant": name, "config": cfg, **write_and_eval(OUT / name, final, lines, "dev"),
           "fold_tau_switch": [[round(float(oof[i][1]), 3), oof[i][2]] for i in sorted(oof)][:1], "escape_picks": picks}
    if incumbent_csv:
        res["vs_incumbent"] = paired(Path(incumbent_csv), OUT / name / "dev_eval/per_medication.csv")
        res["accepted"] = accept(res["vs_incumbent"])
    (OUT / name / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return res


# ------------------------------------------------------------------ steps
def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {
        "incumbent": {"name": "baseline", "config": {"verifier": "v1"}, "csv": str(OUT / "baseline/dev_eval/per_medication.csv")},
        "looks": 0, "log": []}


def save(st):
    STATE.write_text(json.dumps(st, indent=1))


def step(name):
    st = state()
    if any(e["step"] == name for e in st["log"]):
        print(name, "already done"); return
    inc = st["incumbent"]
    cfg = dict(inc["config"])
    if name == "S1":
        cfg["escape"] = True
    elif name == "S2":
        cfg["fc"] = True
    elif name == "S3":
        n0 = load(OUT / "n0_abstention_losses.jsonl")
        pm = pd.read_csv(inc["csv"]); pm = pm[pm.gold_index.notna()]
        exact = {(r.image_id, int(r.gold_index)) for r in pm.itertuples() if r.name_exact}
        rec = sum((x["key"], x["gold_index"]) in exact for x in n0)
        st["gate"] = {"recovered": rec, "n0": len(n0), "run_s3": rec < 53}
        if rec >= 53:
            st["log"].append({"step": "S3", "status": "not run (gate: incumbent recovers %d of %d abstention losses)" % (rec, len(n0))})
            save(st); print(st["log"][-1]); return
        cfg["verifier"] = "s3"
    elif name == "S4":
        cfg["crop_avg"] = True
    try:
        res = score_dev(f"{name}_{'_'.join(k for k, v in sorted(cfg.items()) if v is True) or 'v'}_{cfg['verifier']}", cfg, inc["csv"])
    except SystemExit as e:  # GPU outputs missing (a job failed): record it and let the chain continue
        st["log"].append({"step": name, "status": f"not scored: {e}"}); save(st); print(st["log"][-1]); return
    st["looks"] += 1
    entry = {"step": name, "variant": res["variant"], "config": cfg, "f1": res["f1"], "wrong_drug": res["wrong_drug"],
             "vs_incumbent": res["vs_incumbent"], "accepted": res["accepted"]}
    st["log"].append(entry)
    if res["accepted"]:
        st["incumbent"] = {"name": res["variant"], "config": cfg, "csv": str(OUT / res["variant"] / "dev_eval/per_medication.csv")}
    save(st); print(json.dumps(entry, indent=1))


def final():
    st = state()
    if st["incumbent"]["name"] == "baseline":
        st["test"] = "no step accepted: no test look (pre-registered)"; save(st); print(st["test"]); return
    if "test" in st:
        print("test look already made"); return
    cfg = st["incumbent"]["config"]
    dev, test = prepare(cfg, "dev", "final"), prepare(cfg, "test", "final")
    t, lines, fit_info = refit_predict(dev, test, cfg)
    od = OUT / "final"
    res = {"config": cfg, "fit": fit_info, "test": write_and_eval(od, t, lines, "test", bootstrap=1000)}
    ci = json.loads((od / "test_eval/results.json").read_text())["overall"].get("bootstrap", {})
    res["test_ci"] = ci.get("name_f1") if isinstance(ci, dict) else None
    base = "outputs/cheap9/decide_vt/test_eval/per_medication.csv"
    res["paired_vs_cheap9_10k"] = paired(Path(base), od / "test_eval/per_medication.csv")
    res["compare_models_bootstrap"] = subprocess.run([sys.executable, "compare_models_bootstrap.py", "--a", base, "--b",
                                                      str(od / "test_eval/per_medication.csv")], capture_output=True, text=True).stdout[-1500:]
    (od / "result.json").write_text(json.dumps(res, indent=1))
    st["test"] = res; save(st); print(json.dumps(res, indent=1))


def baseline():
    pages = prepare({"verifier": "v1"}, "dev", "baseline")
    final_, oof, _ = cv(pages, {"verifier": "v1"})
    lines = [sd.page_lines(final_[i], oof[i][0], oof[i][1], oof[i][2]) for i in range(len(final_))]
    print(write_and_eval(OUT / "baseline", final_, lines, "dev"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"baseline": baseline, "final": final}.get(cmd, lambda: step(sys.argv[2]))()
