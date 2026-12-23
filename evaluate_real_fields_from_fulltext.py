#!/usr/bin/env python3
"""Deterministically evaluate real-prescription fields evidenced in full-text output.

The trained adapter emits full-text lines, not structured fields. This evaluator
therefore scores medication names against the beginning of each predicted line,
checks whether gold doses/forms occur in the line, and derives route evidence
from explicit route words or an unambiguous dosage form. It never uses an LLM.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


TOLERANT_CER = 0.20
MISSING = {"", "missing", "none", "null", "n/a", "na", "unknown"}
FORM_ALIASES = {
    "tablet": (r"\bTABLETS?\b", r"\bTABS?\b", r"\bF\s*C\s*TABS?\b"),
    "capsule": (r"\bCAPSULES?\b", r"\bCAPS?\b"),
    "syrup": (r"\bSYRUP\b", r"\bSYP\b"),
    "ampoule": (r"\bAMPOULES?\b", r"\bAMPULES?\b", r"\bAMPS?\b"),
    "cream": (r"\bCREAMS?\b", r"\bCRM\b"),
    "sachet": (r"\bSACHETS?\b",),
    "gel": (r"\bGELS?\b",),
    "vial": (r"\bVIALS?\b",),
    "eye drops": (r"\bEYE\s+DROPS?\b", r"\bOPHTHALMIC\s+DROPS?\b"),
    "nasal drops": (r"\bNASAL\s+DROPS?\b", r"\bNOSE\s+DROPS?\b"),
    "oral drops": (r"\bORAL\s+DROPS?\b",),
    "drops": (r"\bDROPS?\b",),
    "suspension": (r"\bSUSPENSIONS?\b", r"\bSUSP\b"),
    "suppository": (r"\bSUPPOSITORIES\b", r"\bSUPPOSITORY\b", r"\bSUPP\b"),
    "spray": (r"\bSPRAYS?\b",),
    "nasal spray": (r"\bNASAL\s+SPRAYS?\b",),
    "injectable": (r"\bINJECTABLE\b", r"\bINJECTIONS?\b", r"\bINJ\b"),
    "lotion": (r"\bLOTIONS?\b",),
    "ointment": (r"\bOINTMENTS?\b", r"\bOINT\b"),
    "solution": (r"\bSOLUTIONS?\b", r"\bSOLN\b"),
    "shampoo": (r"\bSHAMPOOS?\b",),
    "film": (r"\bFILMS?\b",),
    "inhaler": (r"\bINHALERS?\b", r"\bINHALATION\b"),
    "powder": (r"\bPOWDERS?\b",),
    "patch": (r"\bPATCH(?:ES)?\b",),
}
ROUTE_ALIASES = {
    "oral": (r"\bORAL\b", r"\bP\s*O\b"),
    "topical": (r"\bTOPICAL\b",),
    "im": (r"\bI\s*M\b", r"\bINTRAMUSCULAR\b"),
    "iv": (r"\bI\s*V\b", r"\bINTRAVENOUS\b"),
    "sc": (r"\bS\s*C\b", r"\bSUBCUTANEOUS\b"),
    "nasal": (r"\bNASAL\b", r"\bINTRANASAL\b"),
    "vaginal": (r"\bVAGINAL\b",),
    "ophthalmic": (r"\bOPHTHALMIC\b", r"\bEYE\b"),
    "rectal": (r"\bRECTAL\b", r"\bANAL\b"),
    "sublingual": (r"\bSUBLINGUAL\b", r"\bS\s*L\b"),
    "inhalation": (r"\bINHALATION\b", r"\bINHALED\b"),
    "otic": (r"\bOTIC\b", r"\bEAR\b"),
}
FORM_TO_ROUTE = {
    "tablet": "oral", "capsule": "oral", "syrup": "oral",
    "suspension": "oral", "sachet": "oral", "oral drops": "oral",
    "film": "oral", "cream": "topical", "gel": "topical",
    "lotion": "topical", "ointment": "topical", "nasal spray": "nasal",
    "nasal drops": "nasal", "eye drops": "ophthalmic",
    "suppository": "rectal", "inhaler": "inhalation",
}


@dataclass(frozen=True)
class Gold:
    image_id: str
    index: int
    medication_name: str
    dose: str
    dosage_form: str
    route: str


@dataclass(frozen=True)
class Pred:
    image_id: str
    index: int
    line: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument(
        "--annotations", type=Path,
        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
    )
    parser.add_argument("--synth-data-dir", type=Path, default=Path("data/SynthPresV1"))
    parser.add_argument("--split-file", type=Path,
                        help="JSON from make_real_split.py; restricts scoring to --split")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--name-cer-threshold", type=float, default=0.70)
    parser.add_argument(
        "--name-match", choices=("strict", "canonical"), default="strict",
        help="strict: normalised names must be equal. canonical: also ignore spaces, strength/"
             "dose numbers, dosage-form and release words, and a leading R/RX marker.")
    parser.add_argument(
        "--gold-from-annotations", action="store_true",
        help="Score against the medications in --annotations (e.g. a corrected gold) instead of the "
             "gold_medications stored in the prediction rows.")
    parser.add_argument(
        "--safety-lexicon", type=Path,
        help="Drug lexicon for the wrong-real-drug safety metric: predicted lines whose leading 1-3 "
             "words name a lexicon drug but are not an exact match to the paired gold medication.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def norm(value: Any) -> str:
    text = "" if value is None else str(value).upper()
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def present(value: Any) -> bool:
    return value is not None and str(value).strip().lower() not in MISSING


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def safe_cer(gt: str, pred: str) -> float:
    return levenshtein(gt, pred) / len(gt) if gt else (0.0 if not pred else float(len(pred)))


def clean_pred_line(line: str) -> str:
    value = norm(line)
    parts = value.split()
    while parts and parts[0] in {"R", "RX"}:
        parts.pop(0)
    return " ".join(parts)


def predicted_name_view(line: str, gold_name: str) -> str:
    words = clean_pred_line(line).split()
    count = max(1, len(norm(gold_name).split()))
    return " ".join(words[:count])


NAME_MATCH = "strict"
NAME_NOISE = re.compile(
    r"\b(\d+(\.\d+)?\s*(MG|G|GM|MCG|ML|IU|%)?|XR|SR|CR|ER|MR|XL|OD|SYRUP|SYRUB|SYR|TAB|TABS|TABLET|"
    r"TABLETS|CAP|CAPS|CAPSULE|CAPSULES|CREAM|GEL|OINT|OINTMENT|DROPS|DROP|SPRAY|AMP|AMPOULE|AMPOULES|"
    r"VIAL|SUSP|SUSPENSION|SACHET|SACHETS|EFF|EFFERVESCENT|LOTION|SUPP|INJ|INJECTION|IM|IV)\b")


def best_pred_view(line: str, gold_name: str) -> str:
    """Predicted-name view compared with the gold name.

    strict: the first k words, k = number of gold-name words (original behaviour).
    canonical: the 1..k+2-word prefix whose canonical key equals the gold key, else the one with the
    lowest CER (so "GAST REG" can match gold "GASTREG" and "CONVENTIN" gold "CONVENTIN XR").
    """
    if NAME_MATCH == "strict":
        return predicted_name_view(line, gold_name)
    words = clean_pred_line(line).split()
    gold_key = name_key(gold_name)
    count = max(1, len(norm(gold_name).split()))
    views = [" ".join(words[:k]) for k in range(1, min(len(words), count + 2) + 1)] or [""]
    return min(views, key=lambda view: (name_key(view) != gold_key, safe_cer(gold_key, name_key(view))))


def name_key(text: str) -> str:
    """Name used for matching: normalised text (strict) or its canonical, spacing-free form."""
    value = clean_pred_line(text)
    if NAME_MATCH == "strict":
        return value
    stripped = re.sub(r"\s+", " ", NAME_NOISE.sub(" ", value)).strip()
    return (stripped or value).replace(" ", "")


def canonical_dose(value: Any) -> str:
    text = norm(value)
    replacements = {
        "MILLIGRAMS": "MG", "MILLIGRAM": "MG", "MGS": "MG",
        "GRAMS": "G", "GRAM": "G", "GMS": "G", "GM": "G",
        "MICROGRAMS": "MCG", "MICROGRAM": "MCG", "UG": "MCG",
        "MILLILITERS": "ML", "MILLILITER": "ML", "MLS": "ML",
        "C C": "CC", "UNITS": "UNIT",
    }
    for old, new in replacements.items():
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return re.sub(r"[^A-Z0-9/]", "", text)


def detect_forms(line: str) -> set[str]:
    text = norm(line)
    found = {
        form for form, patterns in FORM_ALIASES.items()
        if any(re.search(pattern, text) for pattern in patterns)
    }
    if "nasal spray" in found:
        found.discard("spray")
    if found & {"eye drops", "nasal drops", "oral drops"}:
        found.discard("drops")
    return found


def canonical_form(value: Any) -> str:
    if not present(value):
        return ""
    detected = detect_forms(str(value))
    if detected:
        return sorted(detected, key=lambda x: (-len(x), x))[0]
    text = norm(value).lower()
    return text[:-1] if text.endswith("s") else text


def canonical_route(value: Any) -> str:
    if not present(value):
        return ""
    text = norm(value)
    for route, patterns in ROUTE_ALIASES.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return route
    aliases = {"anal": "rectal", "otal": "otic", "eye drop": "ophthalmic",
               "nasal spray": "nasal", "nasal drops": "nasal",
               "suppositories": "rectal", "injection": ""}
    return aliases.get(str(value).strip().lower(), str(value).strip().lower())


def route_evidence(line: str, forms: set[str]) -> tuple[set[str], str]:
    text = norm(line)
    explicit = {
        route for route, patterns in ROUTE_ALIASES.items()
        if any(re.search(pattern, text) for pattern in patterns)
    }
    if explicit:
        return explicit, "explicit"
    inferred = {FORM_TO_ROUTE[form] for form in forms if form in FORM_TO_ROUTE}
    return inferred, "inferred" if inferred else "absent"


def load_rows(path: Path) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("key")
            if not isinstance(key, str) or not key:
                raise ValueError(f"Missing key at line {number}")
            previous = selected.get(key)
            if previous is None or not row.get("error") or previous.get("error"):
                selected[key] = row
    if not selected:
        raise ValueError(f"No records in {path}")
    return list(selected.values())


def synth_first_tokens(data_dir: Path) -> set[str]:
    tokens = set()
    for path in (data_dir / "samples" / "train").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for line in data.get("medicines", []):
            value = norm(line)
            if value:
                tokens.add(value.split()[0])
    return tokens


def exact_pairs(golds: list[Gold], preds: list[Pred]):
    candidates: dict[str, list[Pred]] = defaultdict(list)
    for pred in preds:
        candidates[predicted_name_view(pred.line, "X")].append(pred)
    pairs = []
    used_g: set[int] = set()
    used_p: set[int] = set()
    # Exactness depends on gold token count, so test all pairs deterministically.
    for gold in golds:
        for pred in preds:
            if pred.index in used_p:
                continue
            if name_key(gold.medication_name) == name_key(best_pred_view(pred.line, gold.medication_name)):
                pairs.append((gold, pred, "EXACT"))
                used_g.add(gold.index)
                used_p.add(pred.index)
                break
    return pairs, [g for g in golds if g.index not in used_g], [p for p in preds if p.index not in used_p]


def align(golds: list[Gold], preds: list[Pred], threshold: float):
    if not golds or not preds:
        return [], list(golds), list(preds)
    size = max(len(golds), len(preds))
    costs = np.ones((size, size), dtype=float)
    for i, gold in enumerate(golds):
        for j, pred in enumerate(preds):
            costs[i, j] = safe_cer(
                name_key(gold.medication_name),
                name_key(best_pred_view(pred.line, gold.medication_name)),
            )
    rows, cols = linear_sum_assignment(costs)
    pairs, used_g, used_p = [], set(), set()
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i < len(golds) and j < len(preds) and costs[i, j] <= threshold:
            pairs.append((golds[i], preds[j], "FUZZY"))
            used_g.add(i); used_p.add(j)
    return pairs, [g for i, g in enumerate(golds) if i not in used_g], [p for j, p in enumerate(preds) if j not in used_p]


def score_pair(gold: Gold, pred: Pred, category: str, seen_tokens: set[str]) -> dict[str, Any]:
    pred_name = best_pred_view(pred.line, gold.medication_name)
    gt_key, pred_key = name_key(gold.medication_name), name_key(pred_name)
    gt_name = norm(gold.medication_name)
    forms = detect_forms(pred.line)
    gold_form = canonical_form(gold.dosage_form)
    routes, route_source = route_evidence(pred.line, forms)
    gold_route = canonical_route(gold.route)
    gold_dose = canonical_dose(gold.dose) if present(gold.dose) else ""
    line_dose = canonical_dose(pred.line)
    name_exact = gt_key == pred_key
    dose_correct = bool(gold_dose and gold_dose in line_dose) if gold_dose else None
    form_correct = bool(gold_form and gold_form in forms) if gold_form else None
    route_correct = bool(gold_route and gold_route in routes) if gold_route else None
    available = [name_exact]
    available += [x for x in (dose_correct, form_correct, route_correct) if x is not None]
    return {
        "image_id": gold.image_id, "gold_index": gold.index, "pred_index": pred.index,
        "category": category, "raw_prediction": pred.line,
        "gold_medication_name": gold.medication_name, "predicted_name_view": pred_name,
        "name_exact": name_exact, "name_cer": safe_cer(gt_key, pred_key),
        "name_char_edits": levenshtein(gt_key, pred_key), "name_gt_chars": len(gt_key),
        "synth_seen_first_token": bool(gt_name and gt_name.split()[0] in seen_tokens),
        "gold_dose": gold.dose, "dose_present": bool(gold_dose),
        "dose_evidence": bool(re.search(r"\d", pred.line)), "dose_correct": dose_correct,
        "gold_dosage_form": gold.dosage_form, "form_present": bool(gold_form),
        "predicted_forms": "|".join(sorted(forms)), "form_evidence": bool(forms),
        "form_correct": form_correct,
        "gold_route": gold.route, "route_present": bool(gold_route),
        "predicted_routes": "|".join(sorted(routes)), "route_source": route_source,
        "route_correct": route_correct, "all_available_fields_correct": all(available),
    }


def omission(gold: Gold, seen_tokens: set[str]) -> dict[str, Any]:
    gt_name = norm(gold.medication_name)
    gold_dose = canonical_dose(gold.dose) if present(gold.dose) else ""
    gold_form = canonical_form(gold.dosage_form)
    gold_route = canonical_route(gold.route)
    return {
        "image_id": gold.image_id, "gold_index": gold.index, "pred_index": None,
        "category": "OM", "raw_prediction": "", "gold_medication_name": gold.medication_name,
        "predicted_name_view": "", "name_exact": False, "name_cer": 1.0,
        "name_char_edits": len(name_key(gold.medication_name)),
        "name_gt_chars": len(name_key(gold.medication_name)),
        "synth_seen_first_token": bool(gt_name and gt_name.split()[0] in seen_tokens),
        "gold_dose": gold.dose, "dose_present": bool(gold_dose), "dose_evidence": False,
        "dose_correct": False if gold_dose else None,
        "gold_dosage_form": gold.dosage_form, "form_present": bool(gold_form),
        "predicted_forms": "", "form_evidence": False,
        "form_correct": False if gold_form else None,
        "gold_route": gold.route, "route_present": bool(gold_route),
        "predicted_routes": "", "route_source": "absent",
        "route_correct": False if gold_route else None,
        "all_available_fields_correct": False,
    }


def insertion(pred: Pred) -> dict[str, Any]:
    return {"image_id": pred.image_id, "gold_index": None, "pred_index": pred.index,
            "category": "INS", "raw_prediction": pred.line}


def ratio(rows: Iterable[dict[str, Any]], numerator: str, denominator: str | None = None) -> float:
    items = list(rows)
    if denominator is not None:
        items = [row for row in items if row.get(denominator)]
    return sum(bool(row.get(numerator)) for row in items) / len(items) if items else 0.0


def summarize(gold_rows: list[dict[str, Any]], pred_count: int) -> dict[str, Any]:
    gt_count = len(gold_rows)
    exact = sum(bool(row["name_exact"]) for row in gold_rows)
    precision = exact / pred_count if pred_count else 0.0
    recall = exact / gt_count if gt_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tolerant = sum(row["category"] in ("EXACT", "FUZZY") and row["name_cer"] <= TOLERANT_CER
                   for row in gold_rows)
    t_precision = tolerant / pred_count if pred_count else 0.0
    t_recall = tolerant / gt_count if gt_count else 0.0
    result = {
        "gold_medications": gt_count, "predicted_lines": pred_count,
        "name_exact_count": exact, "name_precision": precision,
        "name_recall": recall, "name_f1": f1,
        "name_tolerant_count": tolerant, "name_tolerant_precision": t_precision,
        "name_tolerant_recall": t_recall,
        "name_tolerant_f1": 2 * t_precision * t_recall / (t_precision + t_recall)
        if t_precision + t_recall else 0.0,
        "name_char_edits": sum(row["name_char_edits"] for row in gold_rows),
        "name_gt_chars": sum(row["name_gt_chars"] for row in gold_rows),
        "name_corpus_cer": sum(row["name_char_edits"] for row in gold_rows)
        / sum(row["name_gt_chars"] for row in gold_rows) if gold_rows else 0.0,
        "all_available_fields_correct_count": sum(
            bool(row["all_available_fields_correct"]) for row in gold_rows
        ),
        "all_available_fields_accuracy": ratio(gold_rows, "all_available_fields_correct"),
    }
    for field in ("dose", "form", "route"):
        eligible = [row for row in gold_rows if row[f"{field}_present"]]
        absent = [row for row in gold_rows if not row[f"{field}_present"]]
        evidence_key = "dose_evidence" if field == "dose" else (
            "form_evidence" if field == "form" else "predicted_routes"
        )
        result[field] = {
            "gold_present": len(eligible),
            "correct": sum(bool(row[f"{field}_correct"]) for row in eligible),
            "accuracy": ratio(eligible, f"{field}_correct"),
            "evidence_count": sum(bool(row.get(evidence_key)) for row in eligible),
            "evidence_coverage": ratio(eligible, evidence_key),
            "gold_missing": len(absent),
            "evidence_when_gold_missing": sum(bool(row.get(evidence_key)) for row in absent),
            "evidence_when_gold_missing_rate": ratio(absent, evidence_key),
        }
    return result


def main() -> int:
    args = parse_args()
    global NAME_MATCH
    NAME_MATCH = args.name_match
    if not 0 <= args.name_cer_threshold:
        raise ValueError("--name-cer-threshold must be non-negative")
    records = load_rows(args.input)
    if (args.split_file is None) != (args.split is None):
        raise ValueError("--split-file and --split must be given together")
    if args.split_file is not None:
        keys = set(json.loads(args.split_file.read_text(encoding="utf-8"))[args.split])
        records = [record for record in records if record["key"] in keys]
        if len(records) != len(keys):
            raise ValueError(f"{args.input} covers {len(records)} of {len(keys)} {args.split} images")
    if args.gold_from_annotations:
        gold_by_key = {Path(str(item.get("image_filename", ""))).stem: item.get("medications", [])
                       for item in json.loads(args.annotations.read_text(encoding="utf-8"))}
        for record in records:
            record["gold_medications"] = gold_by_key[record["key"]]
    seen_tokens = synth_first_tokens(args.synth_data_dir)
    scored: list[dict[str, Any]] = []
    image_meta: dict[str, dict[str, Any]] = {}
    image_stats: dict[str, dict[str, Any]] = {}
    errors = 0
    for record in records:
        image_id = record["key"]
        errors += bool(record.get("error"))
        meds = record.get("gold_medications", [])
        lines = record.get("full_text", [])
        if not isinstance(meds, list) or not isinstance(lines, list):
            raise ValueError(f"{image_id}: invalid medications or full_text")
        golds = [Gold(image_id, i, str(m.get("medication_name") or ""),
                      str(m.get("dose") or ""), str(m.get("dosage_form") or ""),
                      str(m.get("route_of_administration") or ""))
                 for i, m in enumerate(meds) if isinstance(m, dict) and present(m.get("medication_name"))]
        preds = [Pred(image_id, i, line.strip()) for i, line in enumerate(lines)
                 if isinstance(line, str) and line.strip()]
        pairs, gold_left, pred_left = exact_pairs(golds, preds)
        fuzzy, omissions, insertions = align(gold_left, pred_left, args.name_cer_threshold)
        gold_scored = [score_pair(g, p, category, seen_tokens) for g, p, category in pairs + fuzzy]
        gold_scored += [omission(g, seen_tokens) for g in omissions]
        scored += gold_scored + [insertion(p) for p in insertions]
        questions = record.get("gold_questions") or record.get("prescription_questions") or {}
        # The prediction file stores only medications, so recover questions from embedded
        # annotation is impossible; fill them from a sidecar map below when available.
        image_meta[image_id] = {"questions": questions, "gold_count": len(golds)}
        image_stats[image_id] = {
            "gold_rows": gold_scored, "pred_count": len(preds),
            "full_correct": len(preds) == len(golds)
            and all(row["all_available_fields_correct"] for row in gold_scored),
        }

    # Load quality/readability metadata by image key from the original annotations.
    annotation_path = args.annotations
    if annotation_path.is_file():
        annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
        for item in annotations:
            key = Path(str(item.get("image_filename", ""))).stem
            if key in image_meta:
                image_meta[key]["questions"] = item.get("prescription_questions", {}) or {}

    gold_rows = [row for row in scored if row["category"] != "INS"]
    safety = None
    if args.safety_lexicon:
        drug_keys = {line.replace(" ", "") for line in
                     (norm(x) for x in args.safety_lexicon.read_text(encoding="utf-8").splitlines()) if line}

        def names_real_drug(line: str) -> bool:
            words = clean_pred_line(line).split()
            return any("".join(words[:k]) in drug_keys for k in range(1, min(3, len(words)) + 1))

        substitutions = sum(1 for row in scored if row["category"] == "FUZZY" and not row["name_exact"]
                            and names_real_drug(row["raw_prediction"]))
        inserted = sum(1 for row in scored if row["category"] == "INS" and names_real_drug(row["raw_prediction"]))
        predicted = sum(1 for row in scored if row["category"] in ("EXACT", "FUZZY", "INS"))
        safety = {
            "lexicon": str(args.safety_lexicon),
            "wrong_real_drug_substitutions": substitutions,
            "invented_real_drug_lines": inserted,
            "wrong_real_drug_per_predicted_line": (substitutions + inserted) / predicted if predicted else 0.0,
            "wrong_real_drug_substitution_per_gold": substitutions / len(gold_rows) if gold_rows else 0.0,
        }
    pred_total = sum(stats["pred_count"] for stats in image_stats.values())
    overall = summarize(gold_rows, pred_total)
    totals = Counter(row["category"] for row in scored)
    overall.update({
        "exact_name_matches": totals["EXACT"], "fuzzy_name_matches": totals["FUZZY"],
        "matched": totals["EXACT"] + totals["FUZZY"], "omissions": totals["OM"],
        "insertions": totals["INS"], "schema_errors": errors,
        "schema_valid_images": len(records) - errors,
        "schema_validity": (len(records) - errors) / len(records),
        "full_image_correct_count": sum(x["full_correct"] for x in image_stats.values()),
        "full_image_correct_rate": sum(x["full_correct"] for x in image_stats.values()) / len(records),
    })
    if safety is not None:
        overall["safety"] = safety

    def slice_summary(groups: dict[str, list[str]]) -> dict[str, Any]:
        output = {}
        for label, ids in sorted(groups.items()):
            subset = [row for image_id in ids for row in image_stats[image_id]["gold_rows"]]
            pred_count = sum(image_stats[image_id]["pred_count"] for image_id in ids)
            values = summarize(subset, pred_count)
            values["images"] = len(ids)
            output[label] = values
        return output

    slice_defs: dict[str, dict[str, list[str]]] = {
        "primary_language": defaultdict(list), "handwriting_readability": defaultdict(list),
        "image_quality": defaultdict(list), "all_letters_recognizable": defaultdict(list),
        "medication_count": defaultdict(list),
    }
    for image_id, meta in image_meta.items():
        q = meta["questions"]
        slice_defs["primary_language"][str(q.get("primary_language", "unknown"))].append(image_id)
        slice_defs["handwriting_readability"][str(q.get("handwriting_readability", "unknown"))].append(image_id)
        slice_defs["image_quality"][str(q.get("image_quality", "unknown"))].append(image_id)
        slice_defs["all_letters_recognizable"][str(q.get("all_handwritten_letters_recognizable", "unknown"))].append(image_id)
        n = meta["gold_count"]
        slice_defs["medication_count"]["1" if n == 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6+"].append(image_id)

    seen_groups = {
        "seen_first_token_in_synth_train": [r for r in gold_rows if r["synth_seen_first_token"]],
        "unseen_first_token_in_synth_train": [r for r in gold_rows if not r["synth_seen_first_token"]],
    }
    seen_slice = {label: summarize(items, len(items)) for label, items in seen_groups.items()}

    rng = np.random.default_rng(args.seed)
    ids = list(image_stats)
    boot: dict[str, list[float]] = defaultdict(list)
    for _ in range(args.bootstrap):
        selected = rng.choice(ids, size=len(ids), replace=True)
        subset = [row for image_id in selected for row in image_stats[str(image_id)]["gold_rows"]]
        pred_count = sum(image_stats[str(image_id)]["pred_count"] for image_id in selected)
        values = summarize(subset, pred_count)
        for key in ("name_f1", "name_recall", "name_tolerant_f1", "name_corpus_cer",
                    "all_available_fields_accuracy"):
            boot[key].append(values[key])
        for field in ("dose", "form", "route"):
            boot[f"{field}_accuracy"].append(values[field]["accuracy"])
    cis = {key: [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
           for key, vals in boot.items()}

    results = {
        "config": {"input": str(args.input), "split": args.split, "name_cer_threshold": args.name_cer_threshold,
                   "annotations": str(args.annotations),
                   "bootstrap_repetitions": args.bootstrap, "bootstrap_seed": args.seed,
                   "matching": "normalized-name exact first, then Hungarian name CER",
                   "name_match": args.name_match, "gold_from_annotations": args.gold_from_annotations,
                   "evaluation_mode": "field evidence parsed deterministically from full_text",
                   "route_note": "explicit route or unambiguous dosage-form inference; not a directly generated field"},
        "counts": {"images": len(records), "gold_medications": len(gold_rows),
                   "predicted_lines": pred_total},
        "overall": overall, "bootstrap_95_ci": cis,
        "slices": {name: slice_summary(groups) for name, groups in slice_defs.items()},
        "synth_seen_token_slice": seen_slice,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scored).to_csv(args.outdir / "per_medication.csv", index=False)
    (args.outdir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    pct = lambda x: f"{100*x:.2f}%"
    frac = lambda n, d: f"{n}/{d} = {pct(n / d if d else 0.0)}"
    cer = lambda values: (
        f"{values['name_char_edits']}/{values['name_gt_chars']} = "
        f"{pct(values['name_corpus_cer'])}"
    )
    lines = [
        "# Real-prescription field evaluation", "",
        "> Predictions are full-text lines. Dose/form are detected from line evidence; route is explicit or inferred from an unambiguous form.", "",
        "## How every metric is calculated", "",
        "1. Normalize names by uppercasing, replacing every non-`A-Z0-9` character with a space, collapsing spaces, and stripping.",
        "2. Within each image, pair normalized-exact medication names first. Pair remaining gold/predicted lines with Hungarian assignment using name CER as cost. Accept a fuzzy pair only when `name CER <= 0.70`; otherwise it becomes an omission/insertion.",
        "3. `name CER = total Levenshtein character edits / total normalized gold-name characters`. An omitted name contributes deletion of every gold character.",
        "4. `name precision = exact name matches / emitted prediction lines`; `name recall = exact name matches / gold medications`; `F1 = 2 × precision × recall / (precision + recall)`.",
        "5. A dose is correct when the canonical gold dose occurs in the aligned line after unit/spacing normalization. A form is correct when a deterministic alias such as `TAB→tablet` matches. Route evidence is an explicit route or an unambiguous form-to-route rule such as `tablet→oral`.",
        "6. Missing gold values are excluded from that field's accuracy denominator. `Evidence when gold missing` is reported separately and is not counted as correct.",
        "7. `All available fields correct` requires exact name plus every non-missing gold dose/form/route to be correct. `Fully correct image` additionally requires equal emitted/gold medication counts and every gold medication to satisfy that rule.",
        f"8. Each 95% CI is the 2.5th and 97.5th percentiles from {args.bootstrap:,} bootstrap resamples of the {len(records):,} image IDs, sampled with replacement using seed {args.seed}.",
        f"9. `Tolerant name` counts an aligned pair as correct when its name CER <= {TOLERANT_CER:.2f}; precision, recall and F1 use the same denominators as the exact metric.",
        "", "## Overall", "", "| Metric | Value | Exact calculation |", "|---|---:|---|",
        f"| Total images | {len(records)} | Direct count of unique prediction records |",
        f"| Schema errors | {errors} | Count of records whose generation could not be parsed as the required JSON schema |",
        f"| Schema-valid images | {pct(overall['schema_validity'])} | {len(records)} − {errors} = {overall['schema_valid_images']}; {overall['schema_valid_images']} / {len(records)} = {pct(overall['schema_validity'])} |",
        f"| Gold medications | {len(gold_rows)} | Count of gold medication objects with a non-missing medication name |",
        f"| Predicted lines | {pred_total} | Count of non-empty strings emitted in all `full_text` arrays |",
        f"| Exact name pairs | {overall['exact_name_matches']} | Count of one-to-one pairs with identical normalized gold name and predicted name prefix |",
        f"| Fuzzy accepted pairs | {overall['fuzzy_name_matches']} | Hungarian pairs with normalized name CER ≤ 0.70 after exact pairs were removed |",
        f"| Omissions | {overall['omissions']} | Gold medications left unmatched after exact and accepted fuzzy matching |",
        f"| Insertions | {overall['insertions']} | Prediction lines left unmatched after exact and accepted fuzzy matching |",
        f"| Exact medication-name precision | {pct(overall['name_precision'])} | {frac(overall['name_exact_count'], pred_total)} |",
        f"| Exact medication-name recall | {pct(overall['name_recall'])} | {frac(overall['name_exact_count'], len(gold_rows))} |",
        f"| Exact medication-name F1 | {pct(overall['name_f1'])} | 2 × {overall['name_precision']:.6f} × {overall['name_recall']:.6f} / ({overall['name_precision']:.6f} + {overall['name_recall']:.6f}) |",
        f"| Tolerant name matches (CER <= {TOLERANT_CER:.2f}) | {overall['name_tolerant_count']} | Aligned pairs whose name CER is at most {TOLERANT_CER:.2f} |",
        f"| Tolerant medication-name F1 | {pct(overall['name_tolerant_f1'])} | precision {pct(overall['name_tolerant_precision'])}, recall {pct(overall['name_tolerant_recall'])} |",
        f"| Medication-name corpus CER | {pct(overall['name_corpus_cer'])} | {cer(overall)} |",
        f"| Dose accuracy | {pct(overall['dose']['accuracy'])} | {frac(overall['dose']['correct'], overall['dose']['gold_present'])}; denominator contains only non-missing gold doses |",
        f"| Dose evidence coverage | {pct(overall['dose']['evidence_coverage'])} | {frac(overall['dose']['evidence_count'], overall['dose']['gold_present'])}; evidence means the aligned line contains a digit |",
        f"| Dose evidence when gold missing | {pct(overall['dose']['evidence_when_gold_missing_rate'])} | {frac(overall['dose']['evidence_when_gold_missing'], overall['dose']['gold_missing'])} |",
        f"| Dosage-form accuracy | {pct(overall['form']['accuracy'])} | {frac(overall['form']['correct'], overall['form']['gold_present'])}; denominator contains only non-missing gold forms |",
        f"| Form evidence coverage | {pct(overall['form']['evidence_coverage'])} | {frac(overall['form']['evidence_count'], overall['form']['gold_present'])}; evidence means the aligned line contains any recognized form alias |",
        f"| Form evidence when gold missing | {pct(overall['form']['evidence_when_gold_missing_rate'])} | {frac(overall['form']['evidence_when_gold_missing'], overall['form']['gold_missing'])} |",
        f"| Route-evidence accuracy | {pct(overall['route']['accuracy'])} | {frac(overall['route']['correct'], overall['route']['gold_present'])}; denominator contains only canonicalizable non-missing gold routes |",
        f"| Route evidence coverage | {pct(overall['route']['evidence_coverage'])} | {frac(overall['route']['evidence_count'], overall['route']['gold_present'])}; evidence is explicit or inferred from an unambiguous form |",
        f"| Route evidence when gold missing | {pct(overall['route']['evidence_when_gold_missing_rate'])} | {frac(overall['route']['evidence_when_gold_missing'], overall['route']['gold_missing'])} |",
        f"| All available fields correct | {pct(overall['all_available_fields_accuracy'])} | {frac(overall['all_available_fields_correct_count'], len(gold_rows))} |",
        f"| Fully correct images | {pct(overall['full_image_correct_rate'])} | {frac(overall['full_image_correct_count'], len(records))} |",
        "", "## Image-bootstrap confidence intervals", "",
        f"Every interval below is calculated from {args.bootstrap:,} image-level resamples as described in step 8.", "",
        "| Metric | Point estimate | 95% CI calculation |", "|---|---:|---|",
    ]
    ci_metrics = [
        ("Medication-name F1", "name_f1", overall["name_f1"]),
        ("Tolerant medication-name F1", "name_tolerant_f1", overall["name_tolerant_f1"]),
        ("Medication-name recall", "name_recall", overall["name_recall"]),
        ("Medication-name CER", "name_corpus_cer", overall["name_corpus_cer"]),
        ("Dose accuracy", "dose_accuracy", overall["dose"]["accuracy"]),
        ("Dosage-form accuracy", "form_accuracy", overall["form"]["accuracy"]),
        ("Route-evidence accuracy", "route_accuracy", overall["route"]["accuracy"]),
        ("All available fields correct", "all_available_fields_accuracy", overall["all_available_fields_accuracy"]),
    ]
    for label, key, value in ci_metrics:
        low, high = cis[key]
        lines.append(
            f"| {label} | {pct(value)} | 2.5th percentile = {pct(low)}; "
            f"97.5th percentile = {pct(high)} |"
        )
    for slice_name, groups in results["slices"].items():
        lines += ["", f"## Slice: {slice_name.replace('_', ' ')}", "",
                  "Image and medication columns are direct counts after filtering to the named group. Every rate cell displays `numerator/denominator = rate`.", "",
                  "| Group | Images | Medications | Name recall | Name CER (edits/chars) | Dose acc. | Form acc. | Route acc. |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for label, values in groups.items():
            lines.append(
                f"| {label} | {values['images']} | {values['gold_medications']} | "
                f"{frac(values['name_exact_count'], values['gold_medications'])} | {cer(values)} | "
                f"{frac(values['dose']['correct'], values['dose']['gold_present'])} | "
                f"{frac(values['form']['correct'], values['form']['gold_present'])} | "
                f"{frac(values['route']['correct'], values['route']['gold_present'])} |"
            )
    lines += ["", "## SynthPres vocabulary-transfer slice", "",
              "The seen group contains gold names whose normalized first token occurs in a SynthPres training target; the unseen group contains all others. Every rate shows its numerator and denominator.", "",
              "| Gold first token | Medications | Name recall | Name CER (edits/chars) | Dose acc. | Form acc. | Route acc. |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, values in results["synth_seen_token_slice"].items():
        lines.append(
            f"| {label} | {values['gold_medications']} | "
            f"{frac(values['name_exact_count'], values['gold_medications'])} | {cer(values)} | "
            f"{frac(values['dose']['correct'], values['dose']['gold_present'])} | "
            f"{frac(values['form']['correct'], values['form']['gold_present'])} | "
            f"{frac(values['route']['correct'], values['route']['gold_present'])} |"
        )
    (args.outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.outdir / 'results.json'}")
    print(f"Wrote {args.outdir / 'per_medication.csv'}")
    print(f"Wrote {args.outdir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
