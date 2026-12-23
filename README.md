# RPVD: read, propose, verify, decide

Anonymous review copy of the code, protocol and model outputs behind the paper. It covers:
- the trained readers (RPVD-2B/4B/8B/G4B);
- the decision stage (propose, verify, decide);
- every baseline, ablation and analysis in the paper.

You can reproduce the work at two levels:

| Level | What it reproduces | Needs | Time |
|---|---|---|---|
| **A. From released outputs** | Every scored number: 583 prediction files re-scored exactly, including bootstrap CIs. Every decision run is redone from its slots. The main system's slots are rebuilt from its readings. Paper statistics (CIs, paired tests, risk-coverage, workload) are recomputed and compared. | CPU only, the Rosheta dataset | ~1–2 h on 16 cores |
| **B. From scratch** | Line crops, cross-fitted verifier, readers (SFT + GRPO), nine readings, decision stage | One 64 GB GPU per job, the Rosheta dataset | ~40 GPU-hours for RPVD-8B + stage (measured times below) |

No model weights are distributed. Level B retrains them with the exact commands and hyper-parameters of the paper's runs.

---

## 1. Setup

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # exact versions of the paper's environment; see the file for CUDA vs ROCm
```

The paper's runs used Python 3.10.12, PyTorch 2.7.1 (ROCm 6.3), Transformers 5.16.1 and PEFT 0.20.0, on AMD MI210 (64 GB) GPUs.

## 2. Data

**Rosheta** has 2,000 handwritten Egyptian prescription pages with drug-level annotations and the train/dev/test split (980/300/700, 20 excluded). It is gated, research-only data. **Request access through the Rosheta dataset page** (cited in the paper; link withheld for anonymous review) and download it. Then run:

```bash
python prepare_data.py --rosheta /path/to/rosheta
```

This links the images into `images/` and writes the annotation files the code reads (`normalized_gold_v1/`). It also checks the result against a fingerprint of the annotations used in the paper, and against the split file shipped here. It writes the training labels to `normalized_gold_v3_corrected/`: the original gold, with the 102 train-page drug-name spellings in `data/train_name_normalization.csv` mapped to the registered product. The readers were trained on these labels. Dev/test gold is not modified, and every reported score uses the original gold.

This repository contains no prescription images and no annotations. What it does ship is listed in [data/README.md](data/README.md): split files, drug lexicons and the public drug catalogue the search uses.

## 3. Level A: reproduce the numbers from the released outputs

The released outputs are in `outputs/`, gzip-compressed. Some readers also copied text from the page headers, such as prescriber names, clinic addresses and phone numbers. In the Rosheta outputs, such text and all Arabic-script text were replaced with `[redacted]`; drug-lexicon fields (`entry`, `name`, `options`, `choice`) were left unchanged, and the Bangladeshi and IEHHR outputs are unchanged. Training-split files are not included. For every system in the paper the outputs hold:
- the raw model readings for dev and test;
- the slots with their lexicon candidates and features;
- the verifier probabilities;
- the final predictions;
- every scored `results.json`.

Gold-derived fields were also removed: page gold lines, slot correctness labels, and the gold names of line boxes. `restore_gold.py` rebuilds them from the dataset. `outputs/GOLD_STRIPPED.json` lists, file by file, what was removed.

```bash
find outputs -name '*.gz' -exec gunzip {} +   # decompress the released outputs
bash scripts/00_cpu_reproduce.sh /path/to/rosheta
```

The script runs four checks and exits non-zero if any comparison fails:
1. **Re-score every released prediction file** with the configuration recorded in its `results.json`. It compares name F1, precision, recall, wrong-drug rate and the bootstrap CI (`check_numbers.py`).
2. **Rerun the decide step** (keep/drop classifier, 5-fold CV by page on dev, one test pass) for every nine-reading pipeline. It checks that `test_pred.jsonl` is byte-identical.
3. **Rebuild the main system's slots** from its released readings (propose step). Because of the redaction, this can differ slightly on pages whose readings contained header text.
4. **Recompute the paper statistics** and compare them with the released copies: page-bootstrap CIs (10,000 resamples, seed 42), paired tests, breakdowns, risk-coverage, workload, and the shared-settings ablation.

Expected main result (RPVD-8B + stage, 700 test pages, 2,313 gold drugs): **name F1 60.99**, precision 70.6, wrong-drug rate 28.24% of output lines (`outputs/cheap9/decide_vt/test_eval/results.json`).

[REPRODUCE.md](REPRODUCE.md) maps every table and figure to its released outputs, the script that computes it, and the exact command in [provenance/job_commands.md](provenance/job_commands.md).

## 4. Level B: retrain and rerun

```bash
source scripts/env.sh                       # paths and fixed settings shared by all steps
bash scripts/10_line_crops.sh               # C1: 3,211 line crops of training pages (released boxes; REGROUND=1 reruns grounding)
bash scripts/20_verifier.sh                 # C4: two cross-fit 8B readers -> held-out readings -> verifier items -> 8B verifier
bash scripts/30_reader.sh 8b                # C1-C3: SFT (real pages + crops [+ pseudo-labels]) -> merge -> GRPO
bash scripts/40_readings.sh trained outputs/readers/8b_rl outputs/readers/8b_sft_merged outputs/rpvd8b
ROBUST=0 bash scripts/50_stage.sh outputs/rpvd8b   # propose -> verify -> decide -> test score
```

- **Other readers:** `30_reader.sh 2b|4b|g4b` trains RPVD-2B/4B/G4B. `40_readings.sh zeroshot <hf-model-id> <dir>` followed by `50_stage.sh <dir>` puts any zero-shot VLM through the stage (Figure 3, Tables 10–11).
- **Slurm:** set `USE_SLURM=1` (and `SBATCH_ARGS`) to submit each GPU step with `sbatch --wait`.
- **Sharding:** set `SHARDS=n` to split readings and verification across jobs. Sharding only parallelises, so the files are the same.
- **Starting points:** every step can start from released files instead of its own upstream output. The verifier can start from the released cross-fit readings (`USE_RELEASED_CROSSFIT=1`), and the stage from the released readings of any reader.

Measured wall time on one MI210:

| Step | Time |
|---|---|
| Grounding for crops (optional) | 4.4 h |
| Cross-fit readers + held-out readings | 2 × 3.4 h |
| Verifier training | 4.3 h |
| RPVD-8B SFT / GRPO | 7.5 h / 9.6 h |
| RPVD-4B SFT / GRPO | 5.9 h / 7.4 h |
| RPVD-2B SFT / GRPO | 4.2 h / 4.9 h |
| Nine readings of 1,000 pages (8B) | ~4 h |
| Verifier on the stage's dev + test slots | 1.6 h |
| Everything else | Minutes on CPU |

**Pseudo-labels (C2).** These come from 27,391 unlabelled pages that are not distributed. Without them, `30_reader.sh` trains on real pages + crops, which is the paper's "without pseudo-labels" reader. That reader scores 60.3 test F1 with the stage, against 61.0 for the full reader (+0.6, not significant; Table 4). Its released outputs are `outputs/paper/pipeline/8b_noC2_rl`. If you have pseudo-label items, `PSEUDO_LABELS=<file> bash scripts/10_line_crops.sh` builds the paper's crops + pseudo-labels file.

**Determinism.**
- **Exact steps:** everything downstream of the readings is deterministic, and Level A checks it byte for byte.
- **GPU steps:** sampling and LoRA training use fixed seeds (42), but GPU kernels are not bit-identical across hardware and library versions. Retrained readers will therefore differ slightly from the released readings. Across three sampling seeds of the readings, the paper's own results span 60.5–61.0 F1.

## 5. Evaluation protocol

- **Fixed on development pages:**
  - search settings (the single-reading rows tune them per system on that system's dev output; the stage uses one fixed setting for every reader);
  - keep/drop classifier and thresholds (5-fold CV by page);
  - verifier epoch;
  - checkpoints (best dev F1 after search);
  - every free choice in the ablations.
- **Test pages:** scored once per system.
- **Metric:** name F1 with canonical name matching, plus the wrong-drug rate (output lines that name a real listed drug other than the gold drug) (`evaluate_real_fields_from_fulltext.py`).
- **Confidence intervals:** page bootstrap with 10,000 resamples and seed 42. Paired tests use the same resampled pages for both systems (`gaps_stats.py`, `final_gaps_numbers.py`, `compare_models_bootstrap.py`).
- **Closed models:** queried through an OpenRouter-compatible API (`predict_closed_api.py`; needs `OPENROUTER_API_KEY`). Their raw answers are released, so they can be re-scored without API calls.

## 6. Repository layout

| Path | Content |
|---|---|
| `*.py` | All code, flat, as run for the paper. Entry points are listed in REPRODUCE.md. |
| `scripts/` | Pipeline scripts (`00`–`50`, `env.sh`) and the per-job wrappers the runs used (`scripts/slurm/`, plain bash, Slurm optional). |
| `prepare_data.py`, `restore_gold.py`, `check_numbers.py` | Data preparation, gold restoration, number checking. |
| `data/` | Lexicons, drug catalogue (MIT, third-party), training-name normalisation. See [data/README.md](data/README.md). |
| `normalized_gold_v1/` | Split files, including the cross-fit halves and the 245/490-page subsets. Annotations are written here by `prepare_data.py`. |
| `provenance/job_commands.md` | The exact command of every one of the 1,665 cluster jobs behind the outputs, grouped by output folder, with wall times. |
| `outputs/` (see §3) | Released model outputs, gzip-compressed, with gold and page-header text removed. |

## License

- **Code:** MIT.
- **`data/external/eg-drugs`:** keeps its own MIT license.
- **Released model outputs:** derived from the Rosheta dataset, and may be used only under the dataset's research-only terms.
