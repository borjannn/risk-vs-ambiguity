#!/usr/bin/env bash
# Login node: fetch a model and the one SAE layer SAE_EXPERIMENT.md needs (the layer job 2 chose).
#   bash scripts/slurm/setup_sae.sh qwen35base
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/slurm/env.sh
KEY="${1:?usage: $0 qwen35base|qwen35|qwen35big}"
[ -f "results/local/$KEY/causal.json" ] || { echo "no results/local/$KEY/causal.json: run jobs 1 and 2 for $KEY first"; exit 1; }
read -r HF SAE LAYER < <(run uv run --frozen python -c "
import json, sys
sys.path.insert(0, 'scripts')
from model_utils import MODELS
from sae_run import SAES
k = sys.argv[1]
print(MODELS[k]['hf_id'], SAES[k], json.load(open(f'results/local/{k}/causal.json'))['selected_layer'])" "$KEY" | tail -n 1)
echo "$HF, layer $LAYER of $SAE"
bash scripts/slurm/setup_cluster.sh "$HF"
run uv run --frozen hf download "$SAE" config.json "layer$LAYER.sae.pt"
echo "SAE ready"
