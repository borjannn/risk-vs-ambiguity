#!/bin/bash
# Job 4: exploratory analyses after the freeze (EXPLORATORY_DESIGNS.md) for one model.
#   1. scripts/activation_extras.py  tasks 22, 28, 20 from job 1's cache (CPU)
#   2. scripts/causal_extra.py       aligned direction, rank sweep, closure by frame (GPU)
# Analysis set only; it never reads the 452 human-comparison problems. Needs job 1's cache and
# job 2's causal.json. Finished steps are skipped on resubmission. Job names stay generic.
#   sbatch --export=ALL,MODEL=qwen scripts/slurm/job4.sbatch
#SBATCH --job-name=vezilka-eval
#SBATCH --partition=vezilka-queue
#SBATCH --account=vezilka_gpu_acc
#SBATCH --qos=vezilka_gpu_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${MODEL:?set MODEL=<key from model_utils.MODELS> with --export}"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
OUT=outputs/$MODEL
[ -f $OUT/acts_meta.json ] && [ -f $OUT/causal.json ] || { echo "missing job 1 or 2 output for $MODEL"; exit 1; }
py scripts/slurm/gpu_check.py
[ -f $OUT/extras_align.json ] || py scripts/activation_extras.py --model "$MODEL" --part align
[ -f $OUT/causal_extra.json ] || py scripts/causal_extra.py --model "$MODEL"
[ -f $OUT/extras_frames.json ] || py scripts/activation_extras.py --model "$MODEL" --part frames
[ -f $OUT/extras_distance.json ] || py scripts/activation_extras.py --model "$MODEL" --part distance
echo "done $(date -Is)"
