#!/bin/bash
#SBATCH --job-name=merge
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/merge-%x-%j.out
# Usage: sbatch run_merge.slurm <merge_and_save.py args...>
set -euo pipefail
cd "${RPVD_ROOT:-$(pwd)}"
export HF_HUB_OFFLINE=1
${PYTHON:-python} merge_and_save.py "$@"
