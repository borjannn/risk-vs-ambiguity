#!/usr/bin/env bash
# Prepare the cluster on the LOGIN node (it has internet; GPU jobs then run offline):
# the Python environment and both models' weights. Safe to re-run; it skips what exists.
# data/processed/stimuli.jsonl is gitignored, so copy it over from the laptop first.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/slurm/env.sh
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$REPO/logs" "$REPO/outputs"
[ -f data/processed/stimuli.jsonl ] || { echo "missing data/processed/stimuli.jsonl (scp it from the laptop)"; exit 1; }

run uv sync --frozen --group ml
for m in Qwen/Qwen3.8-27B google/gemma-4-31B-it; do
    run uv run --frozen hf download "$m" --exclude "*.gguf"
done

# Jobs run with HF_HUB_OFFLINE=1: check now that tokenizers and configs load from the cache.
HF_HUB_OFFLINE=1 run uv run --frozen python -c "
from transformers import AutoConfig, AutoTokenizer
for m in ('Qwen/Qwen3.8-27B', 'google/gemma-4-31B-it'):
    AutoTokenizer.from_pretrained(m); AutoConfig.from_pretrained(m); print(m, 'loads offline')"
echo "Setup done. Submit with: cd $REPO && for m in qwen gemma; do sbatch --job-name=rva1-\$m --export=ALL,MODEL=\$m scripts/slurm/job1.sbatch; done"
