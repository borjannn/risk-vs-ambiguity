#!/bin/bash
# Job 1: behavior + activation cache + activation analyses for one model.
#   0. GPU pre-flight (seconds)
#   1. every stimulus in both orders through the model in bf16: A/B probabilities and the
#      residual stream at the decision token, all layers (scripts/local_run.py)
#   2. on the CPUs: behavior vs. the hosted run, H3A / H3B / H3D layer sweeps
#      (scripts/analyse_activations.py)
# Each step is skipped if its output exists, so just resubmit after a timeout.
# Job names are deliberately generic (other cluster users can see them; do not override).
# Submit from the repo root, one job per model:
#   bash scripts/slurm/submit.sh qwen gemma llama qwen35 qwen35base   (also chains job 2)
# or by hand: sbatch --export=ALL,MODEL=<key> scripts/slurm/job1.sbatch   (keys: model_utils.MODELS)
#SBATCH --job-name=vezilka-eval
#SBATCH --partition=vezilka-queue
#SBATCH --account=vezilka_gpu_acc
#SBATCH --qos=vezilka_gpu_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${MODEL:?set MODEL=<key from model_utils.MODELS> with --export}"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py scripts/slurm/gpu_check.py

OUT=outputs/$MODEL
[ -f $OUT/acts_meta.json ] || py scripts/local_run.py --model "$MODEL"
[ -f $OUT/analysis.json ] || py scripts/analyse_activations.py --model "$MODEL"
echo "done $(date -Is)"
