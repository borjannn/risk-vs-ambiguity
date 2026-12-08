"""Task 14 + local rerun of task 15: every stimulus through an open-weights model in bf16.

For each prompt it reads P(A) and P(B) from the first answer token, exactly as the hosted
run did (chat template, "Answer:" as an open assistant turn, thinking off), and caches the
residual stream at the decision position (the last prompt token) for every layer.

Stimuli, each in both orders (the original Option B relabelled A and listed first):
  - choices13k ambiguous problems (2,513): ambiguous, true, uniform, hedged
    (uniform is skipped where it is identical to true)
  - CPC18 ambiguous games (40): ambiguous, true, uniform
  - the synthetic Ellsberg set (240 items, probes/ellsberg_set.jsonl)

Prompts of the same token length are batched together, so there is no padding at all. That
keeps every architecture exact, including Qwen3.8's linear-attention layers.

Outputs, in outputs/<model_key>/:
  records.jsonl       one line per prompt; same fields as the hosted runs, so the existing
                      analysis code (full_run.analyse) reads it unchanged
  index.jsonl         row i of the activation cache -> stim_id, swapped
  acts_bf16.npy       bf16 bits stored as uint16, layer-major [n_layers + 1, n_prompts, d_model]
  acts_meta.json      shape, dtype, model, revision
Usage: uv run --group ml scripts/local_run.py --model qwen [--limit N] [--model-path PATH]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model_utils import MODELS, answer_token_ids, build_prompt_texts, load_model, load_stimuli_for_run, output_dir

MAX_BATCH = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--model-path", help="local path or HF id, overrides the default (used for the tiny smoke model)")
    ap.add_argument("--limit", type=int, help="only the first N problems of each set (smoke tests)")
    ap.add_argument("--out", help="output directory (default outputs/<model>)")
    ap.add_argument("--batch", type=int, default=MAX_BATCH)
    args = ap.parse_args()

    out = Path(args.out) if args.out else output_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "acts_meta.json").exists():
        print(f"{out} already complete, nothing to do")
        return

    spec = MODELS[args.model]
    path = args.model_path or spec["hf_id"]
    tok, model, info = load_model(path, spec)
    device = next(model.parameters()).device
    a_ids, b_ids = answer_token_ids(tok)
    print(f"model {path} on {device}: {info}; answer tokens A={len(a_ids)} B={len(b_ids)}", flush=True)

    stims = load_stimuli_for_run(args.limit)
    texts = build_prompt_texts(tok, stims)  # list of (stim, swapped, text)
    encoded = [tok(t, add_special_tokens=False)["input_ids"] for _, _, t in texts]
    n = len(texts)
    n_states = info["n_layers"] + 1
    d = info["d_model"]
    print(f"{n} prompts, {n_states} residual states of width {d}, "
          f"cache {n * n_states * d * 2 / 1e9:.1f} GB", flush=True)

    acts = np.lib.format.open_memmap(out / "acts_tmp.npy", mode="w+", dtype=np.uint16, shape=(n_states, n, d))
    by_len = {}
    for i, ids in enumerate(encoded):
        by_len.setdefault(len(ids), []).append(i)
    batches = [idx[j:j + args.batch] for _, idx in sorted(by_len.items()) for j in range(0, len(idx), args.batch)]

    records = [None] * n
    t0, done = time.time(), 0
    with torch.inference_mode():
        for bi, idx in enumerate(batches):
            input_ids = torch.tensor([encoded[i] for i in idx], device=device)
            res = model(input_ids=input_ids, output_hidden_states=True, logits_to_keep=1, use_cache=False)
            lp = torch.log_softmax(res.logits[:, -1].float(), dim=-1)
            lp_a = torch.logsumexp(lp[:, a_ids], dim=-1)
            lp_b = torch.logsumexp(lp[:, b_ids], dim=-1)
            top_lp, top_id = lp.max(dim=-1)
            hs = torch.stack([h[:, -1] for h in res.hidden_states], dim=0)  # [states, batch, d]
            acts[:, idx, :] = hs.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
            for k, i in enumerate(idx):
                stim, swapped, _ = texts[i]
                records[i] = {
                    "model": args.model,
                    "stim_id": stim["stim_id"],
                    "dataset": stim["dataset"],
                    "problem_id": stim.get("problem_id"),
                    "condition": stim["condition"],
                    "repeat": 0,
                    "swapped": swapped,
                    "prompt_version": "v2_chat_local",
                    "text": "A" if lp_a[k] > lp_b[k] else "B",
                    "top_logprobs": [["A", float(lp_a[k])], ["B", float(lp_b[k])]],
                    "top1_token": tok.decode([int(top_id[k])]),
                    "top1_logprob": float(top_lp[k]),
                    "prompt_tokens": len(encoded[i]),
                }
            done += len(idx)
            if bi % 50 == 0 or done == n:
                rate = done / (time.time() - t0)
                print(f"{time.strftime('%H:%M:%S')} {done}/{n} prompts, {rate:.1f}/s, "
                      f"~{(n - done) / rate / 60:.0f} min left", flush=True)

    acts.flush()
    del acts
    with (out / "records.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with (out / "index.jsonl").open("w", encoding="utf-8") as f:
        for stim, swapped, _ in texts:
            f.write(json.dumps({"stim_id": stim["stim_id"], "swapped": swapped}) + "\n")
    (out / "acts_tmp.npy").rename(out / "acts_bf16.npy")
    meta = {"model": args.model, "path": path, **info, "n_prompts": n, "n_states": n_states,
            "layout": "[state, prompt, d_model], state 0 = embeddings", "dtype": "bf16 bits as uint16",
            "file": "acts_bf16.npy", "seconds": round(time.time() - t0)}
    (out / "acts_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"done in {meta['seconds']} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
