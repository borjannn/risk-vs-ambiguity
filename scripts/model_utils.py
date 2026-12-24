"""Shared pieces for the local (open-weights) runs: models, prompts, stimuli, problem sets."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STIMULI = ROOT / "data" / "processed" / "stimuli.jsonl"
HEDGED = ROOT / "probes" / "hedged_twins.jsonl"
ELLSBERG = ROOT / "probes" / "ellsberg_set.jsonl"
PILOT_RESULTS = ROOT / "results" / "pilot_results.json"
PREFILL = "Answer:"

MODELS = {
    # Pre-registered (prereg-v1): Qwen decides, Gemma replicates.
    "qwen": {"hf_id": "Qwen/Qwen3.8-27B", "api_name": "qwen3.8-27b"},
    "gemma": {"hf_id": "google/gemma-4-31B-it", "api_name": "gemma4-31b-it"},
    # Added 2026-12-12, after the freeze, so exploratory unless an addendum registers them first.
    # No hosted run exists for these (api_name None).
    #  - llama: a third model family. No dense Llama near 30B exists; 8B was chosen over 70B
    #    so it fits on one GPU. Its smaller size is a confound if it fails.
    #  - qwen35 / qwen35base: the same weights before and after instruction tuning. No base model
    #    of Qwen3.8-27B was published. Both render our prompts to exactly the tokens Qwen3.8 sees.
    "llama": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct", "api_name": None},  # gated: accept the license
    "qwen35": {"hf_id": "Qwen/Qwen3.5-9B", "api_name": None},
    "qwen35base": {"hf_id": "Qwen/Qwen3.5-9B-Base", "api_name": None},
    # Added 2026-12-24 for SAE_EXPERIMENT.md: same size as Qwen3.8-27B, and has a public SAE.
    "qwen35big": {"hf_id": "Qwen/Qwen3.5-27B", "api_name": None},
}


def output_dir(model_key):
    return ROOT / "outputs" / model_key


# ---------------------------------------------------------------- prompts

def user_message(prompt, swapped=False):
    """The user turn of a stimulus; `swapped` relabels the original B as A and lists it first.

    Same as pilot.user_message, repeated here so the GPU runs need no API code.
    """
    assert prompt.endswith("\n" + PREFILL)
    message = prompt.removesuffix("\n" + PREFILL)
    if not swapped:
        return message
    intro, a, b, question = message.split("\n")
    assert a.startswith("Option A: ") and b.startswith("Option B: ")
    return "\n".join([intro, "Option A: " + b.removeprefix("Option B: "), "Option B: " + a.removeprefix("Option A: "), question])


def chat_text(tok, message):
    """The hosted run's request, rendered locally: user turn, then an open assistant turn "Answer:"."""
    return tok.apply_chat_template(
        [{"role": "user", "content": message}, {"role": "assistant", "content": PREFILL}],
        tokenize=False, add_generation_prompt=False, continue_final_message=True, enable_thinking=False,
    )


def build_prompt_texts(tok, stims):
    return [(s, swapped, chat_text(tok, user_message(s["prompt"], swapped))) for s in stims for swapped in (False, True)]


def answer_token_ids(tok):
    """Every vocabulary id that decodes to "A" or "B" once whitespace is stripped."""
    ids = {"A": [], "B": []}
    for piece, i in tok.get_vocab().items():
        core = piece.replace("Ġ", "").replace("▁", "").strip()
        if core in ("A", "B"):
            text = tok.decode([i]).strip()
            if text in ids:
                ids[text].append(i)
    assert ids["A"] and ids["B"], ids
    return sorted(ids["A"]), sorted(ids["B"])


# ---------------------------------------------------------------- models

def load_model(path, spec=None, device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    # use_kernels=False: transformers would otherwise swap in "hub kernels" (Triton code fetched
    # from the Hub), which the cluster jobs can neither download (offline) nor compile (no C
    # compiler). The stock PyTorch modules are also what the hooks in causal.py are tested on.
    kwargs = {"dtype": torch.bfloat16, "device_map": device, "use_kernels": False, "output_loading_info": True}
    try:
        model, loading = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    except ValueError as e:
        if "Unrecognized configuration class" not in str(e):
            raise  # never retry after weights may already sit on the GPU
        from transformers import AutoModelForImageTextToText
        model, loading = AutoModelForImageTextToText.from_pretrained(path, **kwargs)
    # A text-only class loaded from a multimodal checkpoint skips the vision weights (fine), but
    # any missing language-model weight would silently be random: refuse that.
    missing = [k for k in loading.get("missing_keys", []) if "mtp" not in k]
    assert not missing, f"weights missing from the checkpoint: {missing[:10]}"
    model.eval()
    cfg = model.config.get_text_config()
    info = {
        "class": type(model).__name__,
        "n_layers": cfg.num_hidden_layers,
        "d_model": cfg.hidden_size,
        "revision": getattr(model.config, "_commit_hash", None),
        "layer_types": getattr(cfg, "layer_types", None),
    }
    return tok, model, info


def decoder_layers(model):
    """The ModuleList of transformer blocks, whatever wrapper class the checkpoint loads as."""
    import torch

    n = model.config.get_text_config().num_hidden_layers
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n and name.endswith("layers") and "vision" not in name and "audio" not in name:
            if best is None or len(name) < len(best[0]):
                best = (name, mod)
    assert best is not None, "no decoder layer list found"
    return best[1]


# ---------------------------------------------------------------- stimuli and sets

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


def load_stimuli_for_run(limit=None):
    rows = read_jsonl(STIMULI)
    hedged = {r["problem_id"]: r for r in read_jsonl(HEDGED)}
    ells = read_jsonl(ELLSBERG)
    out = []
    for dataset, conds in (("c13k", ("ambiguous", "true", "uniform", "hedged")), ("cpc18", ("ambiguous", "true", "uniform"))):
        amb = sorted({r["problem_id"] for r in rows if r["dataset"] == dataset and r["source_amb"]})
        if limit:
            amb = amb[:limit]
        keep = set(amb)
        for r in rows:
            if r["dataset"] == dataset and r["problem_id"] in keep and r["condition"] in conds:
                if r["condition"] == "uniform" and r["uniform_equals_true"]:
                    continue  # identical prompt to `true`; analyses reuse the true answer
                out.append(r)
        if "hedged" in conds:
            out += [hedged[p] for p in amb]
    out += ells[: limit * 6] if limit else ells
    return out


def problem_sets(rows=None):
    """choices13k ambiguous problems split as in full_run.py: analysis, pilot, blind human-comparison."""
    rows = rows if rows is not None else read_jsonl(STIMULI)
    amb = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"]}
    pilot = set(json.loads(PILOT_RESULTS.read_text())["problem_ids"])
    human = {
        r["problem_id"] for r in rows
        if r["dataset"] == "c13k" and r["source_amb"] and r["human_condition"] and r["human"]["no_feedback"] is not None
    }
    return {"all": amb, "pilot": pilot & amb, "blind": human & amb, "analysis": amb - pilot - human}


# ---------------------------------------------------------------- activation cache

def open_acts(out_dir):
    """Memory-mapped cache [state, prompt, d] (bf16 bits) and its row index."""
    out_dir = Path(out_dir)
    acts = np.load(out_dir / "acts_bf16.npy", mmap_mode="r")
    index = read_jsonl(out_dir / "index.jsonl")
    return acts, index


def bf16_to_f32(x):
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
