#!/bin/bash
# Job 3: the human comparison (pre-registration Amendments 1-3) for one model.
#   1. scripts/steer_human.py       H3C-C, steering on the 452 + 40 CPC18 games (GPU)
#   2. scripts/human_comparison.py  Amendment 1 (model vs. humans) and H3C-A (CPU, minutes)
# These are the first scripts that read the 452 blind human-comparison problems, so the job
# refuses to run unless the tag prereg-v2 (the amendments) is in the checkout's history.
# Needs job 1's cache and job 2's causal.json (the layer). Job names stay generic.
#   sbatch --export=ALL,MODEL=qwen scripts/slurm/job3.sbatch
#SBATCH --job-name=vezilka-eval
#SBATCH --partition=vezilka-queue
#SBATCH --account=vezilka_gpu_acc
#SBATCH --qos=vezilka_gpu_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${MODEL:?set MODEL=<key from model_utils.MODELS> with --export}"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
git -C "$REPO" merge-base --is-ancestor prereg-v2 HEAD || { echo "prereg-v2 (amendments) not in this checkout"; exit 1; }
export PREREG_CHECKED=1   # the container has no git; the scripts trust this host-side check
[ -f outputs/$MODEL/acts_meta.json ] || { echo "missing job 1 cache for $MODEL"; exit 1; }
[ -f outputs/$MODEL/causal.json ] || { echo "missing job 2 causal.json for $MODEL"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py scripts/slurm/gpu_check.py

[ -f outputs/$MODEL/steer_human.json ] || py scripts/steer_human.py --model "$MODEL"
[ -f outputs/$MODEL/human_comparison.json ] || py scripts/human_comparison.py --model "$MODEL"
echo "done $(date -Is)"
