#!/bin/bash
# Job 2: the causal tests (ablation, steering, capability checks) for one model.
# Needs job 1's activation cache (outputs/$MODEL/acts_bf16.npy) and the frozen
# pre-registration: scripts/causal.py refuses to run unless the tag prereg-v1 is in the
# checkout's history. Job names are deliberately generic (other cluster users can see them).
# Submit after job 1, e.g.
#   sbatch --export=ALL,MODEL=qwen --dependency=afterok:<job1 id> scripts/slurm/job2.sbatch
#SBATCH --job-name=vezilka-eval
#SBATCH --partition=vezilka-queue
#SBATCH --account=vezilka_gpu_acc
#SBATCH --qos=vezilka_gpu_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${MODEL:?set MODEL=<key from model_utils.MODELS> with --export}"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
git -C "$REPO" merge-base --is-ancestor prereg-v1 HEAD || { echo "prereg-v1 not frozen in this checkout"; exit 1; }
export PREREG_CHECKED=1   # the container has no git; causal.py trusts this host-side check
[ -f outputs/$MODEL/acts_meta.json ] || { echo "missing job 1 cache for $MODEL"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py scripts/slurm/gpu_check.py

# CAUSAL_OUT names the output file; reruns (e.g. the exploratory logit-scale run) use a new name.
OUT_NAME=${CAUSAL_OUT:-causal.json}
[ -f outputs/$MODEL/$OUT_NAME ] || py scripts/causal.py --model "$MODEL" --out-name "$OUT_NAME"
echo "done $(date -Is)"
