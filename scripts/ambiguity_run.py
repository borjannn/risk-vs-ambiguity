"""GPU run for the wording (W), matching (M) and graded (G) tests. Design: AMBIGUITY_EXPERIMENTS.md.

Reads only data/processed/ambiguity_probes.jsonl (never the 452 blind problems) and the layer that
job 2 selected, from results/local/<model>/causal.json. Saves the answer to every prompt; the
rules are applied afterwards by scripts/analyse_ambiguity.py.

  1. fit       residual stream at the last token of the fit prompts -> directions
  2. baseline  every prompt of the split, no intervention, plus its projection on `unknown`
  3. ablate    mean ablation at that layer, as in job 2 (scripts/causal.py, imported unchanged)

Outputs in outputs/<model>/ambiguity_<split>/: directions.npz, baseline.jsonl, ablate.jsonl and
meta.json. A finished stage is skipped on resubmission.
Usage: uv run --group ml scripts/ambiguity_run.py --model qwen [--split dev] [--model-path P --layer L] [--limit N]
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from build_ambiguity_probes import OUT as PROBES
from build_ambiguity_probes import PHRASINGS
from causal import Intervention
from model_utils import MODELS, ROOT, answer_token_ids, build_prompt_texts, decoder_layers, load_model, output_dir, read_jsonl

TAG = "ambiguity-v1"
MAX_BATCH = 32
N_ABLATE = 300  # confirm problems used under intervention
N_RANDOM = 3


def unit(x):
    n = np.linalg.norm(x)
    assert n > 1e-8, "zero direction"
    return x / n


def make_directions(mean):
    """Unit directions from the mean last-token activation of each condition (fit split)."""
    diff = {k: unit(mean[k] - mean[twin]) for k, (_, twin) in PHRASINGS.items()}
    dirs = {f"own_{k}": d for k, d in diff.items()}
    for k in diff:
        dirs[f"others_{k}"] = unit(np.mean([d for j, d in diff.items() if j != k], axis=0))
    dirs["colour"] = unit(mean["colour_unknown"] - mean["colour_blue"])
    g = np.random.default_rng(0).standard_normal((N_RANDOM, len(dirs["colour"])))
    dirs.update({f"random{i}": unit(x) for i, x in enumerate(g)})
    return {k: d.astype(np.float32) for k, d in dirs.items()}


def ablations(k):
    """Direction name -> label of the run, for the prompts of phrasing k."""
    return {f"own_{k}": "own", f"others_{k}": "others", "colour": "colour", **{f"random{i}": f"random{i}" for i in range(N_RANDOM)}}


class Runner:
    def __init__(self, tok, model, layer):
        self.tok, self.model, self.layer = tok, model, layer
        self.a_ids, self.b_ids = answer_token_ids(tok)
        self.block = decoder_layers(model)[layer]
        self.hook = Intervention(model, decoder_layers(model))

    def __call__(self, stims, direction=None, target=None, keep=None):
        """log P(A) and log P(B) per prompt, in both orders. `keep(h)` maps the last-token state of
        the layer (float32, [batch, d]) to what should be returned for it."""
        texts = build_prompt_texts(self.tok, stims)
        enc = [self.tok(t, add_special_tokens=False)["input_ids"] for _, _, t in texts]
        by_len = {}
        for i, ids in enumerate(enc):
            by_len.setdefault(len(ids), []).append(i)
        lp, kept, state = np.zeros((len(enc), 2)), [None] * len(enc), {}
        if direction is not None:
            self.hook.set({"kind": "ablate_mean", "layer": self.layer, "w": 1.0}, {self.layer: {"d": direction, "mu_uni": target}})
        grab = self.block.register_forward_hook(
            lambda m, a, o: state.update(h=(o[0] if isinstance(o, tuple) else o)[:, -1].float())) if keep else None
        device = next(self.model.parameters()).device
        try:
            with torch.inference_mode():
                for _, idx in sorted(by_len.items()):
                    for j in range(0, len(idx), MAX_BATCH):
                        b = idx[j:j + MAX_BATCH]
                        res = self.model(input_ids=torch.tensor([enc[i] for i in b], device=device), logits_to_keep=1, use_cache=False)
                        logp = torch.log_softmax(res.logits[:, -1].float(), dim=-1)
                        lp[b, 0] = torch.logsumexp(logp[:, self.a_ids], dim=-1).cpu().numpy()
                        lp[b, 1] = torch.logsumexp(logp[:, self.b_ids], dim=-1).cpu().numpy()
                        if keep:
                            for i, v in zip(b, keep(state["h"]).cpu().numpy()):
                                kept[i] = v
        finally:
            self.hook.clear()
            if grab:
                grab.remove()
        return texts, lp, kept


def records(run, texts, lp, kept):
    for (s, swapped, _), (a, b), v in zip(texts, lp, kept):
        r = {k: s[k] for k in ("stim_id", "test", "problem_id", "condition", "rank", "width", "option", "p") if k in s}
        r.update(run=run, swapped=swapped, lp_a=round(float(a), 5), lp_b=round(float(b), 5))
        if v is not None:
            r["projection"] = round(float(v), 5)
        yield r


def save_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--split", default="confirm", choices=("dev", "confirm"))
    ap.add_argument("--model-path")
    ap.add_argument("--layer", type=int, help="smoke tests only: overrides job 2's layer")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, help="only the first N problems of each test (smoke tests)")
    ap.add_argument("--allow-untagged", action="store_true", help="smoke tests only")
    args = ap.parse_args()
    if args.split == "confirm" and not args.allow_untagged:
        # The cluster image has no git, so job5.sbatch checks the tag on the host and says so.
        ok = os.environ.get("PREREG_CHECKED") == "1" or subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", TAG, "HEAD"]).returncode == 0
        assert ok, f"the design is not fixed yet: tag {TAG} is not in this checkout's history"

    out = Path(args.out) if args.out else output_dir(args.model) / f"ambiguity_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    layer = args.layer if args.layer is not None else int(
        json.loads((ROOT / "results" / "local" / args.model / "causal.json").read_text())["selected_layer"])
    stims = [s for s in read_jsonl(PROBES) if not args.limit or s["rank"] < args.limit]
    fit = [s for s in stims if s["split"] == "fit"]
    test = [s for s in stims if s["split"] == args.split]
    t0 = time.time()
    log = lambda msg: print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    tok, model, info = load_model(args.model_path or MODELS[args.model]["hf_id"], MODELS[args.model])
    run = Runner(tok, model, layer)
    log(f"{args.model} split {args.split}, layer {layer} of {info['n_layers']}, {2 * len(fit)} fit and {2 * len(test)} test prompts")

    if not (out / "directions.npz").exists():
        texts, _, kept = run(fit, keep=lambda h: h)
        conds = np.array([s["condition"] for s, _, _ in texts])
        acts = np.stack(kept)
        mean = {c: acts[conds == c].mean(0) for c in dict.fromkeys(conds.tolist())}
        np.savez(out / "tmp_directions.npz", **{f"dir_{k}": v for k, v in make_directions(mean).items()}, **{f"mean_{k}": v for k, v in mean.items()})
        (out / "tmp_directions.npz").replace(out / "directions.npz")
        log("directions fitted")
    z = np.load(out / "directions.npz")
    dirs = {k[4:]: z[k] for k in z.files if k.startswith("dir_")}
    mean = {k[5:]: z[k] for k in z.files if k.startswith("mean_")}

    if not (out / "baseline.jsonl").exists():
        d = torch.tensor(dirs["own_unknown"], device=next(model.parameters()).device)
        save_jsonl(out / "baseline.jsonl", records("baseline", *run(test, keep=lambda h: h @ d)))
        log("baseline done")

    if not (out / "ablate.jsonl").exists():
        rows = []
        sub = [s for s in test if s["rank"] < N_ABLATE]
        for k, (_, twin) in PHRASINGS.items():
            batch = [s for s in sub if s["test"] == "wording" and s["condition"] in (k, twin)]
            for name, label in ablations(k).items():
                # Target: this phrasing's own stated-probability twin, projected on the direction in use.
                rows += records(f"{k}|{label}", *run(batch, dirs[name], float(mean[twin] @ dirs[name])))
            log(f"ablations for {k} done")
        graded = [s for s in sub if s["test"] == "graded"]
        rows += records("graded|own", *run(graded, dirs["own_unknown"], float(mean["p50"] @ dirs["own_unknown"])))
        save_jsonl(out / "ablate.jsonl", rows)

    meta = {"model": args.model, "path": args.model_path or MODELS[args.model]["hf_id"], "split": args.split, "layer": layer,
            "limit": args.limit, **info, "seconds": round(time.time() - t0)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(f"done in {meta['seconds']} s -> {out}")


if __name__ == "__main__":
    main()
