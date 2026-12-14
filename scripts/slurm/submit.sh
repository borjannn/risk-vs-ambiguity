#!/usr/bin/env bash
# Submit job 1 (behavior + activation cache + analyses) and job 2 (causal tests, starts only
# after job 1 succeeds) for each model key given. Run from the repo root on the login node,
# after scripts/slurm/setup_cluster.sh has downloaded the weights:
#   bash scripts/slurm/submit.sh llama qwen35 qwen35base
# The keys are those in scripts/model_utils.py (MODELS). Job names stay at the generic default
# set in the sbatch files; never pass --job-name here.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || { echo "usage: $0 MODEL_KEY [MODEL_KEY ...]"; exit 1; }
git merge-base --is-ancestor prereg-v1 HEAD || { echo "prereg-v1 not in this checkout's history"; exit 1; }
mkdir -p logs
for m in "$@"; do
    grep -q "^    \"$m\": {" scripts/model_utils.py || { echo "unknown model key: $m"; exit 1; }
    j1=$(sbatch --parsable --export=ALL,MODEL="$m" scripts/slurm/job1.sbatch)
    j2=$(sbatch --parsable --export=ALL,MODEL="$m" --dependency=afterok:"$j1" scripts/slurm/job2.sbatch)
    echo "$m: job 1 = $j1, job 2 = $j2 (after $j1)"
done
