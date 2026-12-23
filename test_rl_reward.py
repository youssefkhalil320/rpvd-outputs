#!/usr/bin/env python3
"""Unit tests for rl_reward.image_reward: run with `pres_vlm/bin/python test_rl_reward.py`."""

from __future__ import annotations

import json
from pathlib import Path

from postprocess_predictions import load_lexicon
from rl_reward import image_reward

LEXICON = load_lexicon(Path("egy_drugs_db.txt"))
GOLD = [{"medication_name": "augmentin", "dose": "1 gm", "dosage_form": "tablet"},
        {"medication_name": "panadol", "dose": None, "dosage_form": "tablet"}]


def answer(*lines: str) -> str:
    return json.dumps({"full_text": list(lines)})


def r(text: str, gold=GOLD):
    return image_reward(text, gold, LEXICON)


def test_invalid_json_scores_zero():
    assert r("I cannot read this").total == 0.0
    assert r('{"full_text": "AUGMENTIN"}').total == 0.0


def test_perfect_read_scores_one():
    result = r(answer("AUGMENTIN 1 GM TAB", "PANADOL TAB"))
    assert abs(result.total - 1.0) < 1e-9, result


def test_empty_answer_scores_valid_bonus_only():
    assert abs(r(answer()).total - 0.1) < 1e-9


def test_near_miss_rescued_by_search_beats_far_miss():
    near = r(answer("AUGMENTN 1 GM", "PANADOL"))
    far = r(answer("XQZWKL 1 GM", "PANADOL"))
    assert near.hits == 2, near
    assert near.total > far.total
    assert near.total < 1.0  # own read was not exact


def test_hallucinated_line_is_penalised():
    clean = r(answer("AUGMENTIN 1 GM", "PANADOL"))
    extra = r(answer("AUGMENTIN 1 GM", "PANADOL", "BRUFEN 400"))
    assert extra.extra_lines == 1
    assert abs((clean.total - extra.total) - 0.9 * 0.3 / 2) < 1e-9


def test_more_correct_drugs_more_reward():
    one = r(answer("AUGMENTIN 1 GM"))
    two = r(answer("AUGMENTIN 1 GM", "PANADOL"))
    assert two.total > one.total > r(answer()).total


def test_reward_is_bounded():
    many = r(answer(*[f"BRUFEN {i}" for i in range(20)]))
    assert many.total == 0.0  # floored: never below invalid JSON
    assert many.valid


def test_page_without_gold_meds():
    assert abs(image_reward(answer(), [], LEXICON).total - 1.0) < 1e-9
    assert image_reward(answer("BRUFEN"), [], LEXICON).total < 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all reward tests passed")
