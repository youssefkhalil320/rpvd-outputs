# Shared settings for the pipeline scripts. Source it from the repository root: `source scripts/env.sh`.
export RPVD_ROOT="${RPVD_ROOT:-$(pwd)}"
export PYTHON="${PYTHON:-python}"
export WANDB_MODE="${WANDB_MODE:-offline}"          # training logs locally unless WANDB_API_KEY is set
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ORIGINAL_GOLD=normalized_gold_v1/merged_normalized_gold_annotations.json         # every score uses this
TRAIN_LABELS=normalized_gold_v3_corrected/merged_normalized_gold_annotations.json # original gold + train-name normalisation
SPLIT=normalized_gold_v1/real_train_dev_test_split_v2.json
SEARCH_LIST=data/drug_lexicon_v3_train.txt          # lexicon used by the decision stage
TRAIN_LIST=data/drug_lexicon_v2_train.txt           # lexicon used by training-time search / rewards
SAFETY_LIST=data/drug_lexicon_v2_external.txt       # lexicon for the wrong-drug metric
STAGE_SEARCH=0.1,0.2,0.5,0.0,0                      # stage search setting (alpha,beta,threshold,cluster,pool), fixed for every reader
VERIFIER="${VERIFIER:-outputs/verifier_8b_v1/dev_eval/epoch_2_adapter}"

# The original runs split GPU jobs into shards only for parallelism; one shard gives the same files.
SHARDS="${SHARDS:-1}"

# Run a scripts/slurm/*.slurm wrapper: through sbatch when USE_SLURM=1 (blocking), else directly with bash.
wrap() {
  local script="scripts/slurm/$1"; shift
  if [[ "${USE_SLURM:-0}" == 1 ]]; then sbatch --wait ${SBATCH_ARGS:-} "$script" "$@"; else bash "$script" "$@"; fi
}

evaluate() {  # evaluate PRED_JSONL OUTDIR SPLIT
  "$PYTHON" evaluate_real_fields_from_fulltext.py --input "$1" --outdir "$2" --annotations "$ORIGINAL_GOLD" \
    --gold-from-annotations --name-match canonical --safety-lexicon "$SAFETY_LIST" \
    --split-file "$SPLIT" --split "$3" --bootstrap 1000 --seed 42 > /dev/null
  "$PYTHON" -c "import json,sys; o=json.load(open(sys.argv[1]))['overall']; print(f\"{sys.argv[1]}: name F1 {100*o['name_f1']:.2f}  wrong-drug {100*o['safety']['wrong_real_drug_per_predicted_line']:.2f}%\")" "$2/results.json"
}
