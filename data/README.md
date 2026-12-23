# Data shipped with the code

No prescription images or annotations are included. Request the Rosheta dataset from
the Rosheta dataset page (cited in the paper; link withheld for anonymous review), then run `python prepare_data.py --rosheta <dir>`.

| File | What it is | Used by |
|---|---|---|
| `drug_lexicon_v3_train.txt` | 30,207 Egyptian product names, one upper-case normalised name per line: public catalogues + drug names verified from **training** pages only | the decision stage's lexicon search (all readers) |
| `drug_lexicon_v2_train.txt` | 29,928 names, the earlier version of the same list | search inside SFT/GRPO training and rewards, single-reading baselines' checkpoint selection |
| `drug_lexicon_v2_external.txt` | 29,729 names from the public catalogues only (no names from any Rosheta page) | the wrong-drug metric |
| `external/eg-drugs/` | eg-drugs catalogue (github.com/mahmoudfalous/eg-drugs, MIT, commit in `SOURCE.txt`) | lexicon search (product strengths and ingredients) |
| `train_name_normalization.csv` | 102 drug names on **training** pages whose annotated spelling is mapped to the registered product (`key`, medication index, original, normalised). Applied by `prepare_data.py` to build the training labels; dev/test gold is unchanged | reader SFT/GRPO, line-crop targets |

The lexicons were built with `build_drug_lexicon.py` and `build_catalog_names.py` from eg-drugs, the
egyptian-medicine-search catalogue (a public GitHub repository; link withheld for anonymous review) and a public Kaggle
Egyptian online-pharmacy catalogue. Names found on dev or test pages were never added.

Files the scripts create here: `line_crops_train_v3.jsonl` / `extra_crops_v3_only.jsonl` (line-crop training items,
`scripts/10_line_crops.sh`) and, with your own pseudo-labels, `extra_crops_v3_sd2.jsonl`.

Split files are in `../normalized_gold_v1/`:

| File | Content |
|---|---|
| `real_train_dev_test_split_v2.json` | the split used throughout (train 980 / dev 300 / test 700 / excluded 20; near-duplicate photos grouped, `make_real_split_v2.py`) |
| `real_dev_test_split.json` | the earlier dev/test split, needed only to re-score a few early single-reading results |
| `split_v2_force_train.json` | pages forced into train when the v2 split was drawn |
| `crossfit_v1_fold{0,1}.json` | the two halves of the training pages for the cross-fitted verifier |
| `real_split_v2_train{245,490}.json` | training subsets for the data-scaling runs (Figure 12) |
