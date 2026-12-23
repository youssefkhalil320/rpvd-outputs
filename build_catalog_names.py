#!/usr/bin/env python3
"""Brand names from the Kaggle Egyptian online-pharmacy catalogue (data/external/kaggle_pharmacy/Pharmacy_Products.csv,
6,197 products incl. cosmetics and supplements). A product's brand = its leading words up to the first descriptor,
form, strength or punctuation token (max 4 words); its first two words and (if >= 4 letters) first word are added
too. Writes one upper-case name per line to data/catalog_kaggle_names.txt."""
import csv, re
STOP = set("""FOR WITH AND OR TO OF IN THE BY FROM ON AT DIETARY SUPPLEMENT SUPPLEMENTS FOOD ORAL TABLETS TABLET TABS TAB
CAPSULES CAPSULE CAPS CAP SYRUP SYR SUSPENSION SUSP DROPS DROP CREAM GEL OINTMENT LOTION SERUM SHAMPOO SPRAY WASH SOAP
CLEANSER MOISTURIZER MOISTURISING MOISTURIZING SUNSCREEN SUNBLOCK BALM OIL MASK TONER POWDER SACHETS SACHET EFFERVESCENT
AMPOULES AMPOULE AMP VIAL INJECTION SOLUTION ELIXIR LIQUID FACE SKIN HAIR BODY BABY KIDS ADULT ADULTS MEN WOMEN EYE EAR
NASAL VAGINAL RECTAL SUPPOSITORIES SUPPOSITORY PAIN RELIEF FEVER ANTI TREATMENT FLAVOR FLAVOUR STRAWBERRY ORANGE LEMON
MINT VANILLA PACK BOX BOTTLE TUBE PIECES PCS SIZE""".split())
names = set()
for row in csv.DictReader(open("data/external/kaggle_pharmacy/Pharmacy_Products.csv", encoding="utf-8")):
    words = []
    for w in re.split(r"\s+", row["name"].upper().strip()):
        if re.search(r"[,&()+|/]", w):
            w = re.split(r"[,&()+|/]", w)[0]
            if w and not re.search(r"\d", w) and w not in STOP:
                words.append(w)
            break
        w = re.sub(r"[^A-Z0-9\-']", "", w)
        if not w or re.search(r"\d", w) or w in STOP or len(words) == 4:
            break
        words.append(w)
    words = [w.strip("-'") for w in words if w.strip("-'")]
    if not words:
        continue
    names.add(" ".join(words))
    if len(words) >= 2:
        names.add(" ".join(words[:2]))
    if len(words[0]) >= 4:
        names.add(words[0])
open("data/catalog_kaggle_names.txt", "w").write("\n".join(sorted(names)) + "\n")
print(len(names), "names")
