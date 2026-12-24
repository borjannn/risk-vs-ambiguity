"""T: the same choices with the model's thinking mode off and on. Design: MECHANISM_EXPERIMENTS.md.

Off is the prompt of the main runs. On lets the model think, stops at its end-of-thinking marker (or
at the token limit, marked `truncated`), then opens the answer with "Answer:" and reads P(A) and
P(B) as in the main runs. Results are appended after every batch, so a resubmitted job continues.

Writes outputs/<model>/mechanism_<main|pilot>/thinking.jsonl, with the thinking text.
Usage: uv run --group ml scripts/thinking_run.py --model qwen [--pilot] [--max-new 3072]
"""

import json
import time
import zlib

import torch

from mech_utils import Net, batches, log, records, render, start
from model_utils import PREFILL, read_jsonl, user_message

# How each chat template opens and closes thinking: (opened by the model rather than the prompt, end marker, text after it).
FORMATS = {"<think>": ("", "</think>", "\n\n"), "<|channel>": ("<|channel>thought\n", "<channel|>", "")}
BATCH = 32
# The checkpoints' own sampling settings (generation_config.json) are used; this is the fallback.
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 0.95}


class Plain:
    """A prompt without token groups, for Net.answers."""

    def __init__(self, tok, stim, swapped, text):
        self.stim, self.swapped, self.key = stim, swapped, (stim["problem_id"], stim["condition"], swapped)
        self.text, self.ids = text, tok(text, add_special_tokens=False)["input_ids"]


def thinking_format(tok):
    vocab = tok.get_vocab()
    found = [v for k, v in FORMATS.items() if k in vocab and v[1] in vocab]
    assert len(found) == 1, "this model's thinking format is not known"
    return found[0]


def thinking_prompt(tok, stim, swapped):
    return tok.apply_chat_template([{"role": "user", "content": user_message(stim["prompt"], swapped)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True, reasoning_effort="low")


def split_trace(generated, opening, closing):
    """(thinking text, was it closed by the model?, did the model think at all?)"""
    text, closed, _ = generated.partition(closing)
    if opening:
        if not text.startswith(opening):
            return "", True, False  # answered without opening a thinking block
        text = text.removeprefix(opening)
    return text.strip(), bool(closed), True


def main():
    args, out, _, _, problems, tok, model = start("thinking", lambda ap: ap.add_argument("--max-new", type=int, default=3072))
    net = Net(tok, model)
    opening, closing, after = thinking_format(tok)
    path = out / "thinking.jsonl"
    done = set()
    if path.exists():
        done = {(r["run"], r["problem_id"], r["condition"], r["swapped"]) for r in read_jsonl(path)}
    stims = problems("think", ("unknown", "p50", "true"))

    def write(rows):
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    if not any(k[0] == "off" for k in done):
        write(net.evaluate(render(tok, stims), "off"))
        log("thinking off: done")

    todo = [Plain(tok, s, w, thinking_prompt(tok, s, w)) for s in stims for w in (False, True)]
    todo = [p for p in todo if ("on", *p.key) not in done]
    stop = model.generation_config.eos_token_id
    stop = [*([stop] if isinstance(stop, int) else stop or [tok.eos_token_id]), tok.get_vocab()[closing]]
    sampling = {} if model.generation_config.do_sample else SAMPLING
    todo, t0 = batches(todo, lambda p: len(p.ids), BATCH), time.time()
    log(f"thinking on: {sum(map(len, todo))} prompts in {len(todo)} batches, at most {args.max_new} tokens each")
    for n, batch in enumerate(todo):
        ids = torch.tensor([p.ids for p in batch], device=net.device)
        torch.manual_seed(zlib.crc32(repr([p.key for p in batch]).encode()))  # not hash(), which changes between runs
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new, eos_token_id=stop,
                                 pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else stop[0], **sampling)[:, ids.shape[1]:].tolist()
        rows = []
        for p, g in zip(batch, gen):
            end = next((i for i, t in enumerate(g) if t in stop), None)
            text = tok.decode(g if end is None else g[: end + 1], skip_special_tokens=False)
            trace, _, thought = split_trace(text, opening, closing)
            answer = Plain(tok, p.stim, p.swapped, f"{p.text}{opening}{trace}\n{closing}{after}{PREFILL}")
            with torch.inference_mode():
                rec = records("on", [answer], net.answers([answer]))[0]
            rows.append({**rec, "truncated": end is None, "thought": thought, "n_tokens": len(g) if end is None else end + 1, "trace": trace})
        write(rows)
        tokens = sum(r["n_tokens"] for r in rows)
        log(f"batch {n + 1}/{len(todo)}: {tokens / len(rows):.0f} tokens per answer, {sum(r['truncated'] for r in rows)} truncated, "
            f"~{(time.time() - t0) / (n + 1) * (len(todo) - n - 1) / 60:.0f} min left")
    (out / "thinking_done.json").write_text(json.dumps({"max_new": args.max_new, "sampling": sampling or "generation_config"}) + "\n")


if __name__ == "__main__":
    main()
