#!/bin/bash
# Job 6: one part of the mechanism experiments (MECHANISM_EXPERIMENTS.md) for one model.
#   PART=patch     scripts/patch_run.py      where the avoidance comes from (GPU)
#   PART=subspace  scripts/subspace_run.py   other tokens, several layers, learned subspaces (GPU)
#   PART=thinking  scripts/thinking_run.py   thinking off and on (GPU; continues when resubmitted)
# followed by scripts/analyse_mechanism.py (CPU). Never reads the 452 human-comparison problems and
# needs no output of jobs 1-5. PILOT=1 uses 40 problems; without it the design must be tagged
# mechanism-v1. Job names stay generic.
#   sbatch --export=ALL,MODEL=qwen,PART=patch,PILOT=1 scripts/slurm/job6.sbatch
#SBATCH --job-name=vezilka-eval
#SBATCH --partition=vezilka-queue
#SBATCH --account=vezilka_gpu_acc
#SBATCH --qos=vezilka_gpu_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${MODEL:?set MODEL=<key from model_utils.MODELS> with --export}"
case "${PART:?set PART=patch, subspace or thinking with --export}" in patch|subspace|thinking) ;; *) echo "unknown PART $PART"; exit 1;; esac
FLAG=""; [ "${PILOT:-0}" = 1 ] && FLAG="--pilot"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL, $PART ${FLAG:-main}) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
if [ -z "$FLAG" ]; then
    git -C "$REPO" merge-base --is-ancestor mechanism-v1 HEAD || { echo "mechanism-v1 (the design) is not in this checkout"; exit 1; }
    export PREREG_CHECKED=1   # the container has no git; the scripts trust this host-side check
fi
[ -f data/processed/stimuli.jsonl ] || { echo "missing data/processed/stimuli.jsonl (scp it from the laptop)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py scripts/slurm/gpu_check.py

py scripts/build_mechanism_probes.py --check
py "scripts/${PART}_run.py" --model "$MODEL" $FLAG
py scripts/analyse_mechanism.py --model "$MODEL" $FLAG
echo "done $(date -Is)"
