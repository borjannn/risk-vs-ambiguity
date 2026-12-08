"""A tiny random-weight copy of a real checkpoint, for smoke tests on a CPU.

It keeps the real tokenizer, chat template, model class and layer pattern (e.g. Qwen3.8's
three linear-attention layers per full-attention layer) and shrinks every width, so the
whole pipeline (loading, prompts, answer tokens, activation cache, hooks) runs in seconds.
Its answers are noise; only the plumbing is being tested.
Usage: uv run --group ml scripts/make_tiny_model.py Qwen/Qwen3.8-27B OUT_DIR
"""

import json
import sys
from pathlib import Path

import transformers
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

SMALL_TEXT = {
    "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "global_head_dim": 16, "num_global_key_value_heads": 2,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "mtp_num_hidden_layers": 0,
}
SMALL_VISION = {
    "depth": 1, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "global_head_dim": 16,
}


def shrink(d, values):
    for k, v in values.items():
        if d.get(k) is not None:
            d[k] = v


def main(hf_id, out):
    src = snapshot_download(hf_id, allow_patterns=["*.json", "*.jinja", "*.model", "tokenizer*"])
    raw = json.loads((Path(src) / "config.json").read_text())
    text = raw.get("text_config", raw)
    full = text.get("num_hidden_layers")
    types = list(text.get("layer_types") or [])
    # Enough layers to include the first full-attention layer, so every layer kind is present.
    n = max(types.index("full_attention") + 1 if "full_attention" in types else 4, 2)
    text["num_hidden_layers"] = n
    for k, v in list(text.items()):  # any per-layer list
        if isinstance(v, list) and len(v) == full:
            text[k] = v[:n]
    shrink(text, SMALL_TEXT)
    for name in ("vision_config", "audio_config"):
        if isinstance(raw.get(name), dict):
            shrink(raw[name], SMALL_VISION)
            if "out_hidden_size" in raw[name]:
                raw[name]["out_hidden_size"] = text["hidden_size"]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "config.json").write_text(json.dumps(raw, indent=2))
    cfg = AutoConfig.from_pretrained(out)
    model = getattr(transformers, raw["architectures"][0])._from_config(cfg)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(src).save_pretrained(out)
    print(f"{type(model).__name__}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
          f"{n} layers {text.get('layer_types', '')} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
