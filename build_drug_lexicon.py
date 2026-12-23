#!/usr/bin/env python3
"""Build the merged Egyptian drug lexicon used for search (lexicon snapping) and matching.

Sources (no gold labels):
  * eg-drugs (github.com/mahmoudfalous/eg-drugs, MIT, 26,562 products): brand = product name up to
    the first strength/pack/form token, plus its active ingredients;
  * egy_drugs_db.txt (original list);
  * the medicine-search catalog (brand/family `b`, product `n` brand part, ingredients `s`).
Optionally (--review-csv + --review-splits) adds names verified by the drug-name review
(real products, variants, generics, and intended names of typos/abbreviations backed by web or
image evidence) whose gold mentions occur only in the given splits — use `train` when tuning on dev,
so the lexicon never contains names discovered from dev/test gold.
Writes one upper-case normalised name per line.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd

FORM_OR_STRENGTH = re.compile(
    r"^(\d.*|.*\d.*|X\d+|TAB|TABS|TABLET|TABLETS|F|FC|C|CAP|CAPS|CAPSULE|CAPSULES|SYRUP|SYR|SUSP|"
    r"SUSPENSION|AMP|AMPS|AMPOULE|AMPOULES|VIAL|VIALS|CREAM|GEL|OINT|OINTMENT|DROPS|DROP|SPRAY|"
    r"SACHET|SACHETS|EFF|EFFERVESCENT|LOTION|SHAMPOO|SUPP|SUPPOSITORIES|INJ|INJECTION|SOLUTION|SOL|"
    r"POWDER|GRANULES|LOZENGES|PATCH|WASH|SOAP|SERUM|INHALER|PENFILL|PENFILLS|PEN|ORAL|TOPICAL|"
    r"VAGINAL|NASAL|EYE|EAR|IM|IV|SC|ML|MG|GM|G|MCG|IU|UNITS|PACK|BOTTLE|TUBE|JAR|BOX|PIECES|"
    r"STRIPS|FILM|ODF|CHEWABLE|DISPERSIBLE|RETARD|SR|XR|CR|ER|MR|XL|OD)$")


def norm(value) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9]", " ", str(value or "").upper())).strip()


def brand_part(product: str) -> str:
    words = []
    for word in norm(product).split():
        if words and FORM_OR_STRENGTH.match(word):
            break
        words.append(word)
    return " ".join(words)


VARIANT_WORD = re.compile(r"^([A-Z]{1,2}\d{1,3}|PLUS|FORTE|ADVANCE|ADVANCED|ADV|EXTRA|MAX|JUNIOR|ADULT|ADULTS|KIDS|"
                          r"CHILD|BABY|NEW|COMPOUND|COMP|COMB|DUO|TRIO|LIGHT|ULTRA|PRO|SR|XR|CR|MR|ER|XL|OD|DS|N|D|C|M|S|H)$")


def variant_part(product: str) -> str:
    """Brand plus the variant words that follow it (CORTIPLEX B6, CENTROPAX ADVANCE, OMEZ D) - v3 lists only."""
    words = brand_part(product).split()
    rest = norm(product).split()[len(words):]
    for word in rest:
        if not VARIANT_WORD.match(word):
            break
        words.append(word)
    return " ".join(words)


def ingredients(text: str) -> list[str]:
    parts = []
    for part in re.split(r"\+|,|/|&", str(text or "")):
        parts.append(norm(re.sub(r"\(.*?\)", "", part)))
        parts += [norm(q) for q in re.findall(r"\((.*?)\)", part)]
    return [p for p in parts if len(p) >= 3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eg-drugs-csv", type=Path, required=True)
    parser.add_argument("--egy-db", type=Path, default=Path("egy_drugs_db.txt"))
    parser.add_argument("--catalog-json", type=Path)
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--review-splits", nargs="*", default=["train"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v3", action="store_true",
                        help="v3 list: review names count when ANY of their gold mentions is in --review-splits (names "
                             "known from train labels), abbreviations keep the written form too, and product variants "
                             "(brand + variant words) are added")
    parser.add_argument("--no-variants", action="store_true", help="v3 without the product-variant entries (ablation)")
    args = parser.parse_args()

    names: dict[str, str] = {}

    def add(name: str, source: str) -> None:
        name = norm(name)
        if len(name) >= 2 and name not in names:
            names[name] = source

    frame = pd.read_csv(args.eg_drugs_csv)
    for product, active in zip(frame["name"], frame["active"]):
        add(brand_part(product), "eg-drugs")
        if args.v3 and not args.no_variants:
            add(variant_part(product), "eg-drugs-variant")
        for item in ingredients(active):
            add(item, "eg-drugs-ingredient")
    for line in args.egy_db.read_text(encoding="utf-8").splitlines():
        add(line, "egy_drugs_db")
    if args.catalog_json:
        catalog = json.loads(args.catalog_json.read_text(encoding="utf-8"))
        for record in catalog.get("records") or catalog.get("data") or []:
            if isinstance(record, dict):
                add(record.get("b"), "catalog")
                add(brand_part(record.get("n")), "catalog")
                if args.v3 and not args.no_variants:
                    add(variant_part(record.get("n")), "catalog-variant")
                for item in ingredients(record.get("s")):
                    add(item, "catalog-ingredient")
    added_from_review = 0
    if args.review_csv:
        allowed = set(args.review_splits)
        for row in csv.DictReader(args.review_csv.open(encoding="utf-8")):
            splits = {item.split(":")[0] for item in row["splits"].split()}
            if not splits or (not (splits & allowed) if args.v3 else not splits <= allowed):
                continue
            category, evidence = row["category"], row["evidence_type"]
            if category in ("REAL_PRODUCT_NOT_IN_LIST", "VARIANT_OF_LISTED_BRAND", "GENERIC_OR_INGREDIENT"):
                candidates = [row["gold_name"], row["intended_name"]]
            elif category in ("ANNOTATOR_TYPO", "ABBREVIATION") and evidence.startswith(("web", "image")):
                candidates = [row["intended_name"]] + ([row["gold_name"]] if args.v3 and category == "ABBREVIATION" else [])
            elif args.v3 and category == "ABBREVIATION":
                candidates = [row["gold_name"]]
            else:
                continue
            for candidate in candidates:
                before = len(names)
                add(brand_part(candidate), f"review:{category}")
                if args.v3 and not args.no_variants:
                    add(variant_part(candidate), f"review:{category}")
                added_from_review += len(names) - before
    args.output.write_text("\n".join(sorted(names)) + "\n", encoding="utf-8")
    sources = {}
    for source in names.values():
        sources[source] = sources.get(source, 0) + 1
    print(f"{len(names)} names -> {args.output}; by first source: {sources}; from review: {added_from_review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
