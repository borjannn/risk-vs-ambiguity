#!/bin/bash
# Job 5: wording, matching and graded tests (AMBIGUITY_EXPERIMENTS.md) for one model.
#   1. scripts/build_ambiguity_probes.py --check  rebuilds the prompts, compares the hash (CPU)
#   2. scripts/ambiguity_run.py                   answers, directions and ablations (GPU)
#   3. scripts/analyse_ambiguity.py               applies the rules (CPU)
# Never reads the 452 human-comparison problems and needs no output of jobs 1-4. Finished steps
# are skipped on resubmission. The confirm split runs only once the design is tagged ambiguity-v1;
# SPLIT=dev is for checking prompts before that. Job names stay generic.
#   sbatch --export=ALL,MODEL=qwen,SPLIT=dev scripts/slurm/job5.sbatch
#   sbatch --export=ALL,MODEL=qwen scripts/slurm/job5.sbatch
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
SPLIT="${SPLIT:-confirm}"
source scripts/slurm/env.sh
export HF_HUB_OFFLINE=1
py() { run uv run --frozen python "$@"; }

echo "job $SLURM_JOB_ID ($MODEL, $SPLIT) on $(hostname), $(date -Is), commit $(git -C "$REPO" rev-parse --short HEAD)"
if [ "$SPLIT" != dev ]; then
    git -C "$REPO" merge-base --is-ancestor ambiguity-v1 HEAD || { echo "ambiguity-v1 (the design) is not in this checkout"; exit 1; }
    export PREREG_CHECKED=1   # the container has no git; the script trusts this host-side check
fi
[ -f data/processed/stimuli.jsonl ] || { echo "missing data/processed/stimuli.jsonl (scp it from the laptop)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py scripts/slurm/gpu_check.py

OUT=outputs/$MODEL/ambiguity_$SPLIT
py scripts/build_ambiguity_probes.py --check
[ -f "$OUT/meta.json" ] || py scripts/ambiguity_run.py --model "$MODEL" --split "$SPLIT"
[ -f "$OUT/results.json" ] || py scripts/analyse_ambiguity.py --model "$MODEL" --split "$SPLIT"
echo "done $(date -Is)"
