# RPVD: saved outputs

Saved model outputs behind the results of the paper *Read, Propose, Verify, Decide: A Local Decision Stage Lifts Every Reader of Handwritten Prescriptions* (anonymous submission).

## What is here

`outputs/` holds the development and test outputs of every system in the paper, as gzip-compressed JSON Lines (`*.jsonl.gz`) and JSON summaries (`*.json`):

- readings: the greedy and sampled readings of each page (`*_answers`, `answers/`, `*_raw`)
- lexicon search results (`*_search`)
- slots with their features, verifier options and verifier probabilities (`*_slots_vt`)
- keep/drop decisions and final predictions (`decide_*`, `*_pred`)
- scores and settings (`result.json`, `summary.json`, `dev_grid.json`)

Records are keyed by the page identifiers of the Rosheta dataset (`key`, `image_filename`).

| folder | contents |
|---|---|
| `paper/` | main RPVD systems, ablations and sampling seeds |
| `generality/` | the decision stage on other readers |
| `fair_compare/`, `zero_shot_fair/` | single-reading baselines, as written and after lexicon search |
| `ocr_baselines/` | OCR pipelines, with and without line extraction |
| `closed_models/` | API readers |
| `bd/`, `iehhr/` | transfer to the Bangladeshi medicine-name and IEHHR datasets |
| `final_gaps/` | verifier-input, matcher, constrained-decoding and retrieval experiments, shared settings, workload |
| `safety/`, `risk_control/` | operating points, flag class, risk control |
| `verifier_size/`, `crossfit/` | verifier size and cross-fitting |
| `more_samples/`, `novel/`, `round_dec03/`, `passk/` | coverage, sampling and negative-result experiments |
| `ablate_decide/`, `slot_vote/`, `cheap9/` | parts of the decision stage |
| `error_analysis/`, `thinking_probe/`, `latency/` | error analysis, thinking modes, timing |

## What is not here

- **The dataset.** Images and gold labels are not included. Obtain the Rosheta dataset from its authors under its terms, and the Bangladeshi and IEHHR datasets from their public sources. Gold-label fields were removed from the outputs; summary counts remain.
- **Training-split files.** Only development and test outputs are included.
- **Personal details read from the page.** Some readers also transcribed printed headers (prescriber names, clinic names, addresses, phone numbers, emails). In the Rosheta outputs, such lines and strings, and all Arabic-script text, were replaced with `[redacted]`. Drug-lexicon names (`entry`, `name`, `options`, `choice`) were left unchanged. Re-running the lexicon search on the redacted readings can therefore differ slightly from the saved search results and predictions, which were produced before redaction. The Bangladeshi and IEHHR outputs are unchanged.
