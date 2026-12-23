#!/usr/bin/env python3
"""IEHHR (ICDAR 2017, Esposalles marriage records) loader, record images and the IEHHR-style scorer.

Splits: the official training records (lines/*_{transcription,category,person}.txt) are split by PAGE into train and
val (every 9th page by id -> val, ~10 of 92 pages); test = the official 253 test records with ground truth from
esposalles_test_with_gt/*.xml (word-level category/person/transcription), matched by idPage + Record + Line.
Gold per record: relevant words (category != other) as (line, text, category, person).

Scorer (line-level, as the competition allows for line-based systems): within each line, predictions and gold words
are aligned one-to-one (Hungarian) maximising the per-word score. Track 1: 1 - CER if the category matches, else 0.
Track 2: 1 - CER if category AND person match, else 0. The readme defines the per-gold-word score and a mean; it does
not say how extra predictions count, so we report the recall-side mean (sum / gold words, the readme's mean), the
precision-side mean (sum / predicted words) and their harmonic mean (primary, penalises over-generation).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

ROOT = Path("data/public/iehhr/IEHHR_data")
CATS = ["name", "surname", "occupation", "location", "state"]
PERSONS = ["husband", "wife", "husbands_father", "husbands_mother", "wifes_father", "wifes_mother", "other_person"]


def _page(key: str) -> int:
    return int(re.match(r"idPage(\d+)_", key).group(1))


def _line_idx(name: str) -> int:
    return int(re.search(r"_Line(\d+)", name).group(1))


def train_records() -> list[dict]:
    out = []
    for d in sorted(ROOT.glob("IEHHR_training_part*/idPage*_Record*")):
        key = d.name
        lines_dir = d / "lines"
        files = {s: lines_dir / f"{key}_{s}.txt" for s in ("transcription", "category", "person")}
        if not all(f.exists() for f in files.values()):
            continue
        parsed = {}
        for s, f in files.items():
            for row in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if ":" in row:
                    lid, val = row.split(":", 1)
                    parsed.setdefault(lid.strip(), {})[s] = val.split()
        images = sorted(lines_dir.glob(f"{key}_Line*.png"), key=lambda p: _line_idx(p.name))
        gold, ok = [], True
        for lid, v in parsed.items():
            t, c, p = v.get("transcription", []), v.get("category", []), v.get("person", [])
            if not (len(t) == len(c) == len(p)):
                ok = False
                continue
            for w, cc, pp in zip(t, c, p):
                if cc in CATS:
                    gold.append({"line": _line_idx(lid), "text": w, "category": cc, "person": pp})
        out.append({"key": key, "page": _page(key), "lines": [str(p) for p in images], "gold": gold, "aligned": ok,
                    "transcription": {_line_idx(k): " ".join(v.get("transcription", [])) for k, v in parsed.items()}})
    return out


def split_records(split: str) -> list[dict]:
    if split == "test":
        return test_records()
    recs = train_records()
    pages = sorted({r["page"] for r in recs})
    val_pages = {p for i, p in enumerate(pages) if i % 9 == 4}
    return [r for r in recs if (r["page"] in val_pages) == (split == "val")]


def test_records() -> list[dict]:
    ns = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}
    gold = defaultdict(list)
    for xml in sorted((ROOT / "esposalles_test_with_gt").glob("*.xml")):
        page = ET.parse(xml).getroot().find("p:Page", ns)
        pid = next(pr.get("value") for pr in page.findall("p:Property", ns) if pr.get("key") == "idPage")
        for region in page.findall("p:TextRegion", ns):
            key = f"idPage{pid}_{region.get('id')}"
            for line in region.findall("p:TextLine", ns):
                li = _line_idx(line.get("id"))
                for word in line.findall("p:Word", ns):
                    props = {pr.get("key"): pr.get("value") for pr in word.findall("p:Property", ns)}
                    text = word.findtext("p:TextEquiv/p:Unicode", default="", namespaces=ns)
                    if props.get("category") in CATS:
                        gold[key].append({"line": li, "text": text, "category": props["category"],
                                          "person": props.get("person", "none")})
    out = []
    for d in sorted((ROOT / "IEHHR_test/Records").glob("idPage*_Record*")):
        images = sorted((d / "lines").glob(f"{d.name}_Line*.png"), key=lambda p: _line_idx(p.name))
        out.append({"key": d.name, "page": _page(d.name), "lines": [str(p) for p in images], "gold": gold.get(d.name, []),
                    "aligned": d.name in gold})
    return out


def record_image(lines: list[str], max_width: int = 1600) -> Image.Image:
    """Line images stacked top to bottom, each numbered in a left margin (0, 1, 2, ...)."""
    ims = [Image.open(p).convert("RGB") for p in lines]
    w = max(im.width for im in ims)
    scale = min(1.0, max_width / (w + 60))
    ims = [im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale)))) for im in ims]
    margin, gap = 60, 6
    H = sum(im.height for im in ims) + gap * (len(ims) + 1)
    W = max(im.width for im in ims) + margin + gap
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    y = gap
    for i, im in enumerate(ims):
        canvas.paste(im, (margin, y))
        draw.text((8, y + im.height // 2 - 14), str(i), fill="black", font=font)
        y += im.height + gap
    return canvas


PROMPT = (
    "This image is one marriage record from a 17th-century marriage licence book of Barcelona Cathedral, handwritten in "
    "old Catalan. Each text line is numbered on the left (0, 1, 2, ...).\n"
    "Extract every word that belongs to a named entity, in reading order. Categories: name (first names), surname "
    "(surnames, including particles such as de), occupation (occupation words), location (place words), state (civil "
    "state, e.g. donzella, viudo). For each word also give the person it describes: husband, wife, husbands_father, "
    "husbands_mother, wifes_father, wifes_mother or other_person.\n"
    "Write one word per output line in the format: line|word|category|person\n"
    "Example: 0|Juan|name|husband\n"
    "Transcribe each word exactly as written. Output nothing else.")


def parse(text: str) -> list[dict]:
    out = []
    for row in (text or "").splitlines():
        parts = [p.strip() for p in row.strip().strip("`").split("|")]
        if len(parts) < 3:
            continue
        try:
            line = int(re.sub(r"\D", "", parts[0]) or "x")
        except ValueError:
            continue
        word, cat = parts[1], parts[2].lower()
        person = parts[3].lower() if len(parts) > 3 else "none"
        if cat not in CATS or not word:
            continue
        for w in word.split():  # one word per entry
            out.append({"line": line, "text": w, "category": cat, "person": person if person in PERSONS else "none"})
    return out


def cer(a: str, b: str) -> float:
    return Levenshtein.distance(a, b) / max(len(b), 1)


def score_record(pred: list[dict], gold: list[dict], track: int = 1) -> tuple[float, int, int]:
    """Sum of per-word scores after one-to-one alignment within lines; returns (sum, n_pred, n_gold)."""
    from scipy.optimize import linear_sum_assignment
    total = 0.0
    lines = {p["line"] for p in pred} | {g["line"] for g in gold}
    for li in lines:
        P = [p for p in pred if p["line"] == li]
        G = [g for g in gold if g["line"] == li]
        if not P or not G:
            continue
        S = np.zeros((len(P), len(G)))
        for i, p in enumerate(P):
            for j, g in enumerate(G):
                if p["category"] == g["category"] and (track == 1 or p["person"] == g["person"]):
                    S[i, j] = max(0.0, 1.0 - cer(p["text"], g["text"]))
        r, c = linear_sum_assignment(-S)
        total += float(S[r, c].sum())
    return total, len(pred), len(gold)


def score(preds: dict, records: list[dict]) -> dict:
    out = {}
    for track in (1, 2):
        s = npred = ngold = 0.0
        for r in records:
            a, b, c = score_record(preds.get(r["key"], []), r["gold"], track)
            s += a; npred += b; ngold += c
        R, P = s / max(ngold, 1), s / max(npred, 1)
        out[f"track{track}"] = {"recall_mean": R, "precision_mean": P, "f": 2 * P * R / max(P + R, 1e-9)}
    # exact entity F1 (case-insensitive text + category, aligned within line)
    tp = npred = ngold = 0
    for r in records:
        pred = preds.get(r["key"], [])
        npred += len(pred); ngold += len(r["gold"])
        used = set()
        for p in pred:
            for j, g in enumerate(r["gold"]):
                if j not in used and g["line"] == p["line"] and g["category"] == p["category"] and g["text"].lower() == p["text"].lower():
                    used.add(j); tp += 1; break
    P, R = tp / max(npred, 1), tp / max(ngold, 1)
    out["exact_entity"] = {"precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "predicted": npred, "gold": ngold}
    return out
