#!/usr/bin/env bash
# Prepare the cluster on the LOGIN node (it has internet; GPU jobs then run offline):
# the Python environment and the models' weights. Safe to re-run; it skips what exists.
# data/processed/stimuli.jsonl is gitignored, so copy it over from the laptop first.
# With no arguments it fetches every model; otherwise only the HF ids given, e.g.
#   bash scripts/slurm/setup_cluster.sh meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3.5-9B Qwen/Qwen3.5-9B-Base
# meta-llama/* is gated: accept the license on its Hugging Face page and log in once with
# `run uv run --frozen hf auth login` (the token is stored under $HF_HOME).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/slurm/env.sh
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$REPO/logs" "$REPO/outputs"
[ -f data/processed/stimuli.jsonl ] || { echo "missing data/processed/stimuli.jsonl (scp it from the laptop)"; exit 1; }

ALL=(Qwen/Qwen3.8-27B google/gemma-4-31B-it meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3.5-9B Qwen/Qwen3.5-9B-Base)
if [ $# -gt 0 ]; then IDS=("$@"); else IDS=("${ALL[@]}"); fi

run uv sync --frozen --group ml
for m in "${IDS[@]}"; do
    # --exclude original/*: Llama's repo also ships the weights in Meta's own format (another 16 GB).
    run uv run --frozen hf download "$m" --exclude "*.gguf" --exclude "original/*"
done

# Jobs run with HF_HUB_OFFLINE=1: check now that tokenizers and configs load from the cache.
HF_HUB_OFFLINE=1 run uv run --frozen python -c "
import sys
from transformers import AutoConfig, AutoTokenizer
for m in sys.argv[1:]:
    AutoTokenizer.from_pretrained(m); AutoConfig.from_pretrained(m); print(m, 'loads offline')" "${IDS[@]}"
echo "Setup done. Submit with scripts/slurm/submit.sh (see its header)."
