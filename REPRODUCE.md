# Where every number comes from

Each row gives the following. Paths are relative to the repository root; `outputs/…` is the released-outputs archive.
- **Outputs:** the released folders holding a result's predictions and scores.
- **Computed by:** the script that turns those folders into the reported number.
- **Command:** where to find the exact command. "§ `outputs/X`" means the section for `outputs/X` in [provenance/job_commands.md](provenance/job_commands.md).

Scores are always:
- name F1 and the wrong-drug rate from `results.json` → `overall` (`name_f1`, `safety.wrong_real_drug_per_predicted_line`) of the test evaluation in that folder;
- CIs and paired tests from `final_gaps_numbers.py` / `gaps_stats.py` (page bootstrap, 10,000 resamples, seed 42), which write `outputs/final_gaps/all_systems_ci.csv`, `size_paired.json` and `breakdowns.json`.

`scripts/00_cpu_reproduce.sh` re-derives all of these from the released outputs.

**Naming:**
- `cheap9`: RPVD-8B + stage, the main system.
- `generality/pipeline/<reader>`: another reader + stage.
- `paper/pipeline/<variant>`: an ablation + stage.
- `fair_compare/<system>`: one reading, with search tuned on that system's own dev output.

## Main text

| Item | Outputs | Computed by | Command |
|---|---|---|---|
| Table 1 (single readers; ours + stage) | `fair_compare/*/result.json` (one reading), `cheap9/decide_vt` | `fair_compare.py`, `slot_decide.py` | § `outputs/fair_compare`, § `outputs/cheap9`; `score_fair_all.sh`, `score_closed_models.sh` patterns in provenance |
| Figure 2 (one test line, nine readings) | `cheap9/test_slots_vt.jsonl` | `mine_figure_examples.py` (rebuilds every test slot's keep score; verified identical to `test_pred.jsonl`) | CPU |
| Figure 3, Tables 10–11 (stage on 13 readers; vote / keep-drop / verifier shares) | `generality/pipeline/*`, `paper/pipeline/gemma3_4b_full_rl`, `cheap9`, `ablate_decide/*`, `safety/astra_verifier` | `slot_decide.py`, `simple_decide.py` (vote, keep/drop without verifier), `final_gaps_numbers.py` | § `outputs/generality/pipeline`, § `outputs/ablate_decide` |
| Table 2 (transfer to IEHHR and Bangladesh prescriptions) | `iehhr/`, `bd/` | `iehhr_pipeline.py`, `bd_pipeline.py` (readings: `iehhr_read.py`, `bd_read.py`) | § `outputs/iehhr`, § `outputs/bd` |
| Table 3 (recipe steps at 2B/4B/8B, one reading and with the stage) | `fair_compare/trained_{2b,4b,8b}_{real,full,rl}`, `fair_compare/paper_*`, `generality/pipeline/{2b,4b,8b}_rl`, `paper/pipeline/*` | `fair_compare.py`, `gaps_stats.py` | § `outputs/generality/*`, § `outputs/paper/*` |
| Table 4 (leave-one-out: crops / pseudo-labels / GRPO) | `paper/pipeline/{8b,2b}_no{C1,C2,C1C2}_rl`, `paper/pipeline/{8b,2b}_noC3`, matching `fair_compare/paper_*` | same | § `outputs/paper/pipeline` |
| Figure 4, Table 18 (risk-coverage, auto-accept targets) | `paper/e5/main8b/{e5,risk_control}.json`, `risk_control/` | `e5_selective.py`, `risk_control.py` | CPU: `python e5_selective.py --dev-slots outputs/cheap9/dev_slots_vt.jsonl --test-slots outputs/cheap9/test_slots_vt.jsonl --outdir <dir>` |
| Table 5 (pharmacists vs machine) | machine rows from `cheap9`; pharmacist sheets are not released | `e3_score.py` | needs the returned study sheets |
| §9 workload | `final_gaps/workload.json` | `workload_accounting.py` | CPU |
| Latency (Table 6 / §5) | `latency/bench.json` | `bench_latency.py` | § `outputs/latency/bench.json` |

## Appendix

| Item | Outputs | Computed by | Command |
|---|---|---|---|
| Table 7 (open-weight zero-shot and OCR baselines) | `zero_shot_fair/*`, `ocr_baselines/*`, `fair_compare/{zs,ocr}_*` | `predict_zero_shot_vlm.py`, `ocr_baselines.py` (+ Qwen3-8B extraction), `fair_compare.py` (`--keep-only-snapped tune` for OCR) | § `outputs/zero_shot_fair`, § `outputs/ocr_baselines` |
| Table 8, Figure 10 (closed models, Haiku 5.5 + stage, API cost) | `closed_models/main`, `closed_models/haiku9`, `fair_compare/closed_*`, `generality/pipeline/closed_haiku55`, `safety/astra_verifier` | `predict_closed_api.py` (`usage.cost` per page is in the raw rows), `fair_compare.py`, `slot_decide.py` | § `outputs/closed_models` |
| Table 9 (stage settings; one fixed search setting for every reader) | — | `slot_vote.py --fixed 0.1,0.2,0.5,0.0,0`, `slot_decide.py` | `scripts/50_stage.sh` |
| Figure 5 (three error kinds on real test lines) | `cheap9/test_slots_vt.jsonl`, `cheap9/test_answers.jsonl` | `mine_figure_examples.py` | CPU |
| Figure 6 (each stage part's gain) | `ablate_decide/cheap9_*`, `cheap9/decide_vt` | `simple_decide.py` | § `outputs/ablate_decide` |
| Figure 7 (readings per page, k = 1…25) | `paper/pipeline/8b_k{1,3,5,17,25}`, `cheap9`, seeds `paper/pipeline/8b_main_seed{1,2}` | `slot_decide.py`, `gaps_stats.py` | § `outputs/paper/pipeline` |
| Figure 8–9 (stage over model size and family) | `generality/pipeline/zs_*`, `fair_compare/zs_*` | as Figure 3 | § `outputs/generality` |
| Table 12 (verifier choice on IEHHR / BD) | `iehhr/verifier_{base,presc,ietrained}`, `bd/verifier_{base,presc,bdtrained}`, `iehhr/decide`, `bd/decide` | `train_verifier.py --prompt {iehhr,bd}`, `iehhr_pipeline.py`, `bd_pipeline.py` | § `outputs/iehhr`, § `outputs/bd` |
| Tables 13–14 (verifier size 2B/4B/8B/32B) | `verifier_size/*` | `train_verifier.py`, `verify_slots.py`, `slot_decide.py`, `score_dev_gate.py` | § `outputs/verifier_size` |
| Table 15, Figure 11 (training signals before GRPO; training path) | `fair_compare/paper_*`, `fair_compare/trained_*`, `paper/4b_noC2`, `*/dev_eval/summary.json` (training curves) | `fair_compare.py`, `gaps_stats.py` | § `outputs/paper`, § `outputs/generality` |
| Figure 12 (labelled pages 245/490/980) | `paper/pipeline/8b_c1_train{245,490,980}`, `fair_compare/paper_8b_c1_train*` | same | § `outputs/paper/pipeline` |
| Table 16 (lexicon reward vs raw reward) | `paper/pipeline/{8b,2b}_rawreward_rl`, `paper/{8b,2b}_rawreward_rl/dev_eval/summary.json`, `fair_compare/paper_*_rawreward_rl` | `train_qwen3vl_2b_grpo.py --reward-mode raw`, `rl_reward.py` | § `outputs/paper/8b_rawreward_rl` |
| Figure 13 (lexicon search on sampled spellings) | `cheap9/test_slots_vt.jsonl` | `slot_vote.py` search (`search_v2.py`) | CPU |
| Table 17 (variants: seeds, set-level RL, likelihood features, test-time augmentation, more readings) | `paper/pipeline/*seed*`, `novel/*`, `more_samples/*` | `slot_decide.py`, `decide_plus.py`, `score_candidates.py`, `set_reward.py` | § `outputs/novel`, § `outputs/more_samples` |
| Figure 14 (slot support vs correctness; recall vs training frequency) | `cheap9/dev_slots_vt.jsonl`, `final_gaps/breakdowns.json` | `final_gaps_numbers.py` | CPU |
| Table 19 (flagging class, dev gates) | `safety/flag_class` | `flag_class.py` | CPU |
| Table 20, Figure 15 (causes of wrong lines; where missed drugs are lost) | `error_analysis/cheap9_{dev,test}`, `paper/e4` | `error_analysis_cheap9.py`, `e4_prefill.py` | CPU |
| Table 21 (reader / GRPO / search ideas that did not help) | `test_eval_v2/*`, `fair_compare/e1_*`, `passk/*`, `novel/*`, `thinking_probe/*` | `fair_compare.py`, `passk.py`, `score_thinking_probe.py`, `rl_variance_check.py` | § of each folder |
| Table 22 (decision-stage ideas that did not help) | `round_dec03/*`, `context_decide/*`, `multiview/*`, `novel/decide_plus`, `safety/*` | `round_dec03.py`, `context_decide.py`, `multiview_fuse.py`, `cardinality_decide.py`, `decide_plus.py` | § `outputs/round_dec03`, § `outputs/multiview` |
| Late baselines J4–J6 (verifier without image / without reading; lexicon-constrained decoding; retrieval prompt; entity-linking matchers) | `final_gaps/{noimage,noreader,trie,retrieval,linker}`, `final_gaps/j456_table.json` | `lexicon_reader_baselines.py`, `linker_baselines.py`, `score_noreader.py`, `collect_gaps.py` | § `outputs/final_gaps/*` |
| Shared search setting / shared keep-drop classifier | `final_gaps/shared_decide_dev.json`, `fair_compare/*/dev_grid.json` | `shared_decide_ablation.py` | CPU |

## Training runs behind the released readers

| Reader | Runs (in provenance) | Script equivalent |
|---|---|---|
| RPVD-8B | § `outputs/8b_crop_pl_v3` (SFT) → § `outputs/8b_crop_pl_v3_merged` → § `outputs/8b_crop_pl_v3_grpo`; readings: § `outputs/crop_chain` (greedy + 16 samples at T=1.0; the main system uses the greedy reading and the first 8 samples) | `scripts/30_reader.sh 8b`, `scripts/40_readings.sh` |
| RPVD-4B / 2B | § `outputs/generality/{4b,2b}_full` → `_full_merged` → `_rl`; readings § `outputs/generality/answers` | `scripts/30_reader.sh 4b|2b` |
| RPVD-G4B | § `outputs/paper/gemma3_4b_full` → `_merged` → `_rl` | `scripts/30_reader.sh g4b` |
| 8B verifier | § `outputs/crossfit/8b_fold{0,1}` → held-out readings → `build_verifier_data.py` → § `outputs/verifier_8b_v1` (epoch-2 adapter) | `scripts/20_verifier.sh` |
| Line boxes for crops | § `outputs/grounding/all_gold_pages.json` (`ground_names.py --mode line`) → `build_line_crops.py` | `scripts/10_line_crops.sh` |

Training checkpoints were chosen by development F1 after search: `*/dev_eval/summary.json` records every epoch or GRPO evaluation, and `merge_and_save.py --best-of` / `run_sample_best.slurm` pick the maximum.
