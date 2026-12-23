#!/usr/bin/env python3
"""Per-image reward for RL on drug-name reading, aligned with the reported pipeline metric.

The model's raw output goes through the same steps as evaluation: parse the full_text JSON,
then postprocess_predictions.postprocess_lines (strip markers, merge fragments, lexicon snap).
Gold and predicted lines are paired with the evaluator's own matching (exact, then Hungarian
on name CER <= 0.70), so the reward and the reported metric cannot drift apart.

    invalid JSON                         -> 0
    otherwise  max(0, 0.1 + 0.9 * value), with
    value = (sum over gold medications of item - EXTRA_LINE_PENALTY * extra_lines) / n_gold
    item  = HIT_WEIGHT  * [post-search name exact]          (rank 1 after search is the gold drug)
          + READ_WEIGHT * (1 - raw name CER, floored at 0)  (how close the model's own read was)
          + TOP10_WEIGHT / rank   if the gold drug is at lexicon rank 2..10 for the raw read
    extra_lines = post-search lines left unmatched (evaluator insertions).
A perfect page scores 1.0; an empty answer to a page with medications scores 0.1. The floor
of 0 keeps a valid answer from ever scoring below invalid JSON (which RL would then prefer).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from evaluate_real_fields_from_fulltext import (
    Gold, Pred, align, best_pred_view, exact_pairs, name_key, norm, present, safe_cer,
)
from postprocess_predictions import postprocess_lines, strip_leading_markers
from qwen3vl_extract_synthpres import extract_fulltext_object

VALID_BONUS = 0.1
HIT_WEIGHT = 0.7
READ_WEIGHT = 0.3
TOP10_WEIGHT = 0.2
EXTRA_LINE_PENALTY = 0.3
NAME_CER_THRESHOLD = 0.70


@dataclass
class Reward:
    total: float
    valid: bool
    n_gold: int = 0
    hits: int = 0
    read_score: float = 0.0
    top10_bonus: float = 0.0
    extra_lines: int = 0
    post_lines: list[str] = field(default_factory=list)
    hit_set: frozenset = frozenset()  # gold indices read exactly after search (for group-level bonuses)

    def components(self) -> dict[str, float]:
        n = max(1, self.n_gold)
        return {"reward/total": self.total, "reward/valid": float(self.valid),
                "reward/hit_rate": self.hits / n, "reward/read": self.read_score / n,
                "reward/top10_bonus": self.top10_bonus / n, "reward/extra_lines": self.extra_lines}


def _total(value: float) -> float:
    return max(0.0, VALID_BONUS + (1 - VALID_BONUS) * value)


def _golds(medications: list[dict[str, Any]]) -> list[Gold]:
    return [Gold("img", i, str(m.get("medication_name") or ""), str(m.get("dose") or ""),
                 str(m.get("dosage_form") or ""), str(m.get("route_of_administration") or ""))
            for i, m in enumerate(medications)
            if isinstance(m, dict) and present(m.get("medication_name"))]


def _match(golds: list[Gold], lines: list[str]):
    preds = [Pred("img", i, line) for i, line in enumerate(lines) if line.strip()]
    pairs, gold_left, pred_left = exact_pairs(golds, preds)
    fuzzy, omissions, insertions = align(gold_left, pred_left, NAME_CER_THRESHOLD)
    return pairs + fuzzy, omissions, insertions


def lexicon_rank(query: str, target: str, lexicon: list[str], limit: int = 10) -> int | None:
    """1-based rank of target among the lexicon entries closest to query, or None beyond limit."""
    if not query:
        return None
    for rank, (entry, _, _) in enumerate(
            process.extract(query, lexicon, scorer=Levenshtein.normalized_distance, limit=limit), 1):
        if entry == target:
            return rank
    return None


def set_name_match(mode: str) -> None:
    """Use the evaluator's strict or canonical name matching for rewards (as in reported scores)."""
    import evaluate_real_fields_from_fulltext as evaluator

    evaluator.NAME_MATCH = mode


def image_reward(raw_text: str, medications: list[dict[str, Any]], lexicon: list[str],
                 snap_threshold: float = 0.4, wrong_drug_penalty: float = 0.0,
                 miss_penalty: float = 0.0, raw_only: bool = False) -> Reward:
    """wrong_drug_penalty: subtracted per gold medication paired with a line whose name search snapped to a
    different lexicon drug (the clinically dangerous case). miss_penalty: per gold medication with no line.
    raw_only: control reward with no lexicon step — hits and extra lines are judged on the model's own lines
    (markers stripped), and there is no top-10 bonus."""
    try:
        lines = [m["full_text"] for m in extract_fulltext_object(raw_text)["medicines"]]
    except Exception:
        return Reward(total=0.0, valid=False)
    golds = _golds(medications)
    if raw_only:
        items = [{"text": t, "snap": None} for t in map(strip_leading_markers, lines) if t]
    else:
        items = postprocess_lines(lines, lexicon, snap_threshold, Counter())
    post_lines = [item["text"] for item in items]
    if not golds:
        value = -EXTRA_LINE_PENALTY * len(post_lines)
        return Reward(total=_total(value if post_lines else 1.0),
                      valid=True, extra_lines=len(post_lines), post_lines=post_lines)

    post_pairs, missed, insertions = _match(golds, post_lines)
    wrong_drugs = sum(1 for g, p, category in post_pairs
                      if category != "EXACT" and items[p.index]["snap"] is not None)
    hits = {g.index for g, _, category in post_pairs if category == "EXACT"}
    raw_lines = [strip_leading_markers(line) for line in lines]
    raw_pairs, _, _ = _match(golds, [line for line in raw_lines if line])
    raw_read = {g.index: p.line for g, p, _ in raw_pairs}

    total_items = read_total = bonus_total = 0.0
    for gold in golds:
        hit = gold.index in hits
        read = 0.0
        bonus = 0.0
        if gold.index in raw_read:
            view = best_pred_view(raw_read[gold.index], gold.medication_name)
            read = max(0.0, 1.0 - safe_cer(name_key(gold.medication_name), name_key(view)))
            if not hit and not raw_only:
                rank = lexicon_rank(view, norm(gold.medication_name), lexicon)
                if rank is not None and rank >= 2:
                    bonus = TOP10_WEIGHT / rank
        total_items += HIT_WEIGHT * hit + READ_WEIGHT * read + bonus
        read_total += read
        bonus_total += bonus
    value = (total_items - EXTRA_LINE_PENALTY * len(insertions)
             - wrong_drug_penalty * wrong_drugs - miss_penalty * len(missed)) / len(golds)
    return Reward(total=_total(value), valid=True,
                  n_gold=len(golds), hits=len(hits), read_score=read_total, top10_bonus=bonus_total,
                  extra_lines=len(insertions), post_lines=post_lines, hit_set=frozenset(hits))
