#!/bin/bash
# Job 7: the sparse-autoencoder experiment (SAE_EXPERIMENT.md) for one model: scripts/sae_run.py
# (GPU), then scripts/analyse_sae.py (CPU). Run scripts/slurm/setup_sae.sh first. Never reads the 452
# human-comparison problems. PILOT=1 uses 40 problems; without it the design must be tagged sae-v1.
# Job names stay generic.
#   sbatch --export=ALL,MODEL=qwen35base,PILOT=1 scripts/slurm/job7.sbatch
#SBATCH --job-name=vezilka-eval
#SBATCH --partition=vezilka-queue
#SBATCH --account=vezilka_gpu_acc
#SBATCH --qos=vezilka_gpu_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${MODEL:?set MODEL=qwen35base, qwen35 or qwen35big with --export}"
FLAG=""; [ "${PILOT:-0}" = 1 ] && FLAG="--pilot"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL, sae ${FLAG:-main}) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
if [ -z "$FLAG" ]; then
    git -C "$REPO" merge-base --is-ancestor sae-v1 HEAD || { echo "sae-v1 (the design) is not in this checkout"; exit 1; }
    export PREREG_CHECKED=1   # the container has no git; the script trusts this host-side check
fi
[ -f data/processed/stimuli.jsonl ] || { echo "missing data/processed/stimuli.jsonl (scp it from the laptop)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py scripts/slurm/gpu_check.py

py scripts/build_sae_probes.py --check
py scripts/sae_run.py --model "$MODEL" $FLAG
py scripts/analyse_sae.py --model "$MODEL" $FLAG
echo "done $(date -Is)"
