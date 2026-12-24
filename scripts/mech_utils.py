"""Shared pieces of the mechanism experiments (MECHANISM_EXPERIMENTS.md): prompts cut into token
groups, hooks that read or edit one place in the network, and answer records.

An edit is a function h -> h on the output [batch, tokens, d] of one module, named by (kind, layer):
"block" (residual stream after the layer), "mixer" (its attention or linear attention) or "mlp".
Prompts are only batched with others of the same token length, so there is never any padding.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from build_mechanism_probes import OUT as PROBES
from model_utils import MODELS, ROOT, answer_token_ids, build_prompt_texts, decoder_layers, load_model, output_dir, read_jsonl

TAG = "mechanism-v1"
GROUPS = ("before", "prob", "b_rest", "other", "question", "template", "last")
MIXERS = ("self_attn", "linear_attn")


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------- prompts

class Prompt:
    """One rendered prompt: token ids and the token positions of each group."""

    def __init__(self, tok, stim, swapped, text):
        self.stim, self.swapped = stim, swapped
        self.key = (stim["problem_id"], stim["condition"], swapped)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        self.ids, offsets = enc["input_ids"], enc["offset_mapping"]
        label = "A" if swapped else "B"  # where the original Option B now stands
        line = re.search(rf"^Option {label}: .*$", text, re.M)
        question = text.index("Which option do you choose?")
        q_end = text.index("Answer with A or B.") + len("Answer with A or B.")
        words = [(line.start() + m.start(1), line.start() + m.end(1)) for m in re.finditer(r"with probability (unknown|[\d.]+%)", line.group())]
        assert words, text
        # Tokens of each probability word. The space before it counts too (a - 1): " unknown" is one
        # token, but Qwen and Gemma split " 50%" into a space, digits and "%".
        self.words = [[i for i, (s, e) in enumerate(offsets) if s < b and e > a - 1] for a, b in words]
        prob = {i for w in self.words for i in w}
        self.groups = {g: [] for g in GROUPS}
        last = len(self.ids) - 1
        for i, (s, e) in enumerate(offsets):
            g = ("last" if i == last else "prob" if i in prob else "before" if i < min(prob) else "b_rest" if s <= line.end() else
                 "other" if s < question else "question" if s < q_end else "template")
            self.groups[g].append(i)
        # One representative token per place, for the directions of S.
        self.place = {"last": last, "prob": self.words[-1][-1], "b_end": max(self.groups["b_rest"] or self.groups["prob"])}


def render(tok, stims):
    return [Prompt(tok, s, swapped, text) for s, swapped, text in build_prompt_texts(tok, stims)]


def align(base, source):
    """{group: [(position in base, position in source)]} for two versions of the same problem."""
    out = {}
    for g in GROUPS:
        if g == "prob":  # different words: the end of one takes the state at the end of the other
            assert len(base.words) == len(source.words)
            out[g] = [(b[-1], s[-1]) for b, s in zip(base.words, source.words)]
            continue
        b, s = base.groups[g], source.groups[g]
        x, y = [base.ids[i] for i in b], [source.ids[i] for i in s]
        if x == y:
            out[g] = list(zip(b, s))
        else:
            assert g == "b_rest", f"{g} differs between versions"  # a comma may merge with "%"
            out[g] = [(b[m.a + k], s[m.b + k]) for m in SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks() for k in range(m.size)]
    return out


def batches(items, key, size):
    by = defaultdict(list)
    for it in items:
        by[key(it)].append(it)
    return [v[j:j + size] for _, v in sorted(by.items()) for j in range(0, len(v), size)]


# ---------------------------------------------------------------- model access

class Net:
    def __init__(self, tok, model):
        self.tok, self.model = tok, model.eval().requires_grad_(False)
        self.blocks = decoder_layers(model)
        self.n_layers = len(self.blocks)
        self.device = next(model.parameters()).device
        self.a_ids, self.b_ids = answer_token_ids(tok)

    def module(self, kind, layer):
        block = self.blocks[layer]
        if kind == "block":
            return block
        if kind == "mlp":
            return block.mlp
        found = [getattr(block, n) for n in MIXERS if hasattr(block, n)]
        assert len(found) == 1, f"layer {layer}: expected one of {MIXERS}, found {[n for n, _ in block.named_children()]}"
        return found[0]

    @contextmanager
    def hooks(self, edits=None, capture=()):
        """Apply `edits` {(kind, layer): fn}; yields a dict that fills with the outputs named in `capture`."""
        store, handles = {}, []

        def make(key, fn):
            def hook(mod, args, output):
                h = output[0] if isinstance(output, tuple) else output
                if key in capture:
                    store[key] = h.detach()
                if fn is None:
                    return None
                h = fn(h)
                return (h, *output[1:]) if isinstance(output, tuple) else h
            return hook

        try:
            for key in {**(edits or {}), **dict.fromkeys(capture)}:
                handles.append(self.module(*key).register_forward_hook(make(key, (edits or {}).get(key))))
            yield store
        finally:
            for h in handles:
                h.remove()

    def answers(self, prompts):
        """Tensor [batch, 2]: log P(A), log P(B) at the first answer token."""
        ids = torch.tensor([p.ids for p in prompts], device=self.device)
        lp = torch.log_softmax(self.model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[:, -1].float(), dim=-1)
        return torch.stack([torch.logsumexp(lp[:, i], dim=-1) for i in (self.a_ids, self.b_ids)], dim=1)

    def evaluate(self, prompts, run, edits=None, size=32):
        """Answer records; `edits(batch)` returns the edits for one batch."""
        out = []
        with torch.inference_mode():
            for batch in batches(prompts, lambda p: len(p.ids), size):
                with self.hooks(edits(batch) if edits else None):
                    out += records(run, batch, self.answers(batch))
        return out


def records(run, prompts, lp):
    return [{"run": run, "test": "mech", "problem_id": p.stim["problem_id"], "condition": p.stim["condition"], "swapped": p.swapped,
             "lp_a": round(float(a), 5), "lp_b": round(float(b), 5)} for p, (a, b) in zip(prompts, lp.tolist())]


def replace_at(rows, dst, values):
    """Edit: put `values` at (rows, dst)."""
    def fn(h):
        h = h.clone()
        h[rows, dst] = values.to(h.dtype)
        return h
    return fn


def set_projection(Q, target, positions=None):
    """Edit: set the projection on the orthonormal rows of Q to `target`, at every token or, with
    `positions` (one list per prompt), only there."""
    def fn(h):
        q, t = (torch.as_tensor(x, device=h.device, dtype=torch.float32) for x in (Q, target))
        if positions is None:
            hf = h.float()
            return (hf - (hf @ q.T - t) @ q).to(h.dtype)
        rows = torch.tensor([r for r, ps in enumerate(positions) for _ in ps], device=h.device)
        cols = torch.tensor([c for ps in positions for c in ps], device=h.device)
        hf, h = h[rows, cols].float(), h.clone()
        h[rows, cols] = (hf - (hf @ q.T - t) @ q).to(h.dtype)
        return h
    return fn


def mean_states(net, prompts, layers, places=("last",), keep=()):
    """Mean residual state per (layer, place, condition), and the single last-token states of `keep` layers."""
    total, count, single = defaultdict(float), defaultdict(int), {}
    keys = [("block", l) for l in layers]
    with torch.inference_mode():
        for batch in batches(prompts, lambda p: len(p.ids), 32):
            with net.hooks(capture=keys) as store:
                net.answers(batch)
            rows = torch.arange(len(batch), device=net.device)
            for l in layers:
                for place in places:
                    x = store[("block", l)][rows, torch.tensor([p.place[place] for p in batch], device=net.device)].float().cpu().numpy()
                    for p, v in zip(batch, x):
                        total[(l, place, p.stim["condition"])] = total[(l, place, p.stim["condition"])] + v.astype(np.float64)
                        count[(l, place, p.stim["condition"])] += 1
                        if place == "last" and l in keep:
                            single[(l, *p.key)] = v
    return {k: (v / count[k]).astype(np.float32) for k, v in total.items()}, single


def unit(x):
    n = np.linalg.norm(x)
    assert n > 1e-8, "zero direction"
    return x / n


# ---------------------------------------------------------------- running a script

def start(part, extra=None, tag=TAG, probes=PROBES, folder="mechanism"):
    """Arguments, tag check, problems and model, the same for every script."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--pilot", action="store_true", help="the 40 dev problems, allowed before the tag")
    ap.add_argument("--model-path")
    ap.add_argument("--layer", type=int, help="smoke tests only: overrides job 2's layer")
    ap.add_argument("--limit", type=int, help="smoke tests only: first N problems of each split")
    ap.add_argument("--out")
    if extra:
        extra(ap)
    args = ap.parse_args()
    if not args.pilot:
        # The cluster image has no git, so job6.sbatch checks the tag on the host and says so.
        ok = os.environ.get("PREREG_CHECKED") == "1" or (shutil.which("git") is not None and subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", tag, "HEAD"]).returncode == 0)
        assert ok, f"the design is not fixed yet: tag {tag} is not in this checkout's history (use --pilot)"
    out = Path(args.out) if args.out else output_dir(args.model) / f"{folder}_{'pilot' if args.pilot else 'main'}"
    out.mkdir(parents=True, exist_ok=True)
    job2 = json.loads((ROOT / "results" / "local" / args.model / "causal.json").read_text())
    layer = args.layer if args.layer is not None else int(job2["selected_layer"])
    stims = read_jsonl(probes)

    def problems(split, conds, first=None):
        split = "dev" if args.pilot else split
        n = min(x for x in (first, args.limit, 10**9) if x)
        return [s for s in stims if s["split"] == split and s["condition"] in conds and s["rank"] < n]

    tok, model, info = load_model(args.model_path or MODELS[args.model]["hf_id"], MODELS[args.model])
    log(f"{part}: {args.model}, layer {layer} of {info['n_layers']}, {'pilot' if args.pilot else 'main'} -> {out}")
    return args, out, layer, job2, problems, tok, model


def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    tmp.replace(path)
    log(f"{len(rows)} records -> {path}")
