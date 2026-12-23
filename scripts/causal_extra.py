"""Exploratory causal tests (tasks 20 and 28, and the rank sweep), added after the freeze.

Designs in EXPLORATORY_DESIGNS.md. Uses only the analysis set, with job 2's splits, hooks and
measures. Directions come from scripts/activation_extras.py --part align (extra_dirs.npz).

  aligned   the behavior-aligned (Lasso) direction: layer chosen by closure on the select split,
            then ablation and steering on the confirm split, at that layer and at job 2's layer.
            Steering is matched in norm to diff-of-means steering at the same layer.
  random    a random direction with the same steering norm at the same layers (control)
  rank      mean ablation of nested subspaces of rank 1, 2, 3, 5 at job 2's layer; rank 1 is
            job 2's own test and must reproduce its closure. The added axes carry no mean gap by
            construction, so flat closure is no evidence for rank 1; a rise counts only if it beats
            the control, which adds random axes instead
  frames    full-strength diff-of-means ablation at job 2's layer on all analysis problems, with
            directions cross-fitted over 5 folds, summarised by gain / mixed / loss frame

Per-problem answers of the confirm and frames runs are saved to causal_extra_problems.jsonl.
Writes outputs/<model>/causal_extra.json.
Usage: uv run --group ml scripts/causal_extra.py --model qwen [--model-path P] [--limit N]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from causal import fit_directions, per_problem, run_prompts, split, summarise
from loss_framing import frame
from model_utils import (MODELS, STIMULI, answer_token_ids, bf16_to_f32, build_prompt_texts, decoder_layers, load_model,
                         open_acts, output_dir, problem_sets, read_jsonl)

RANKS = (1, 2, 3, 5)
ALPHAS = (-2.0, -1.0, 1.0, 2.0)
N_FOLDS = 5


class SubspaceHook:
    """At one layer's output, every position: set the projection on the rows of Q (orthonormal) to
    `target` (ablation), or add the vector `shift` (steering)."""

    def __init__(self, layers_mod):
        self.layers_mod, self.handle = layers_mod, None

    def set(self, layer, Q=None, target=None, shift=None):
        self.clear()
        p = next(self.layers_mod[layer].parameters())
        t = lambda x: None if x is None else torch.tensor(np.asarray(x), device=p.device, dtype=torch.float32)
        Q, target, shift = t(Q), t(target), t(shift)

        def hook(mod, args, output):
            h = output[0] if isinstance(output, tuple) else output
            hf = h.float()
            hf = hf + shift if shift is not None else hf - (hf @ Q.T - target) @ Q
            hf = hf.to(h.dtype)
            return (hf, *output[1:]) if isinstance(output, tuple) else hf

        self.handle = self.layers_mod[layer].register_forward_hook(hook)

    def clear(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--model-path")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, help="cap problems per split (smoke tests)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else output_dir(args.model)
    rows = read_jsonl(STIMULI)
    stim_by_id = {r["stim_id"]: r for r in rows}
    sets = problem_sets(rows)
    same = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    parts = split(sets["analysis"])
    job2 = json.loads((out_dir / "causal.json").read_text())
    dom_layer = int(job2["selected_layer"])
    z = np.load(out_dir / "extra_dirs.npz")
    layers = [int(l) for l in z["layers"]]
    aligned, subspace = dict(zip(layers, z["aligned"])), dict(zip(layers, z["subspace"]))

    # Mean uniform activation per layer (fit split): the ablation target of any direction.
    acts, index = open_acts(out_dir)
    uni_rows = [k for k, e in enumerate(index) if (q := e["stim_id"].split("-"))[0] == "c13k" and int(q[1]) in parts["fit"]
                and (q[2] == "uniform" or (q[2] == "true" and int(q[1]) in same))]
    mu = {l: bf16_to_f32(acts[l + 1][uni_rows]).mean(0) for l in layers}
    dom = fit_directions(out_dir, rows, parts["fit"], layers)[0]

    spec = MODELS[args.model]
    tok, model, info = load_model(args.model_path or spec["hf_id"], spec)
    a_ids, b_ids = answer_token_ids(tok)
    hook = SubspaceHook(decoder_layers(model))
    cap = lambda ids: sorted(ids)[: args.limit] if args.limit else sorted(ids)

    def prompts(ids, conds):
        texts = build_prompt_texts(tok, [stim_by_id[f"c13k-{i}-{c}"] for i in ids for c in conds if f"c13k-{i}-{c}" in stim_by_id
                                         and not (c == "uniform" and i in same)])
        return texts, [tok(t, add_special_tokens=False)["input_ids"] for _, _, t in texts]

    def evaluate(batch, layer=None, **kw):
        if layer is not None:
            hook.set(layer, **kw)
        try:
            return per_problem(batch[0], *run_prompts(model, batch[1], a_ids, b_ids))
        finally:
            hook.clear()

    ablate = lambda Q, l: {"Q": np.atleast_2d(Q), "target": np.atleast_2d(Q) @ mu[l]}
    t0 = time.time()
    log = lambda name, s: print(f"{time.strftime('%H:%M')} {name}: closure {s['closure']} {s['closure_ci95']}, "
                                f"uniform shift {s['shift_uniform']}, higher-EV {s.get('true_higher_ev_share')}", flush=True)
    result = {"model": args.model, "exploratory": True, "meta": info, "dom_layer": dom_layer}
    problems = []

    # 1. The aligned direction's own layer, by job 2's rule on the select split.
    sel_ids = cap(parts["select"])
    sel = prompts(sel_ids, ("ambiguous", "uniform", "true"))
    base = evaluate(sel)
    result["select_aligned"] = {}
    usable = [l for l in layers if np.linalg.norm(aligned[l]) > 0.5]  # all-zero when Lasso keeps nothing
    for l in usable:
        s = summarise(base, evaluate(sel, l, **ablate(aligned[l], l)), sel_ids, stim_by_id, same)
        result["select_aligned"][l] = s
        log(f"select aligned layer {l}", s)
    best = max(usable, key=lambda l: result["select_aligned"][l]["closure"]) if usable else None
    result["aligned_layer"] = best

    # 2. Confirm split.
    con_ids = cap(parts["confirm"])
    con = prompts(con_ids, ("ambiguous", "uniform", "true"))
    base = evaluate(con)
    result["confirm"] = {}

    def confirm(name, l, **kw):
        cur = evaluate(con, l, **kw)
        s = {"layer": l, **summarise(base, cur, con_ids, stim_by_id, same)}
        result["confirm"][name] = s
        problems.extend({"run": name, "problem_id": i, "condition": c, "p": round(v[0], 5), "logit": round(v[2], 4)} for (_, i, c), v in cur.items())
        log(f"confirm {name}", s)

    problems.extend({"run": "confirm_baseline", "problem_id": i, "condition": c, "p": round(v[0], 5), "logit": round(v[2], 4)} for (_, i, c), v in base.items())
    for k in RANKS:
        confirm(f"rank{k}", dom_layer, **ablate(subspace[dom_layer][:k], dom_layer))
    r1, job2_c = result["confirm"]["rank1"]["closure"], job2["primary_test"]["closure"]
    result["rank1_reproduces_job2"] = {"now": r1, "job2": job2_c, "ok": abs(r1 - job2_c) < 0.02}
    print(result["rank1_reproduces_job2"], flush=True)
    assert args.limit or result["rank1_reproduces_job2"]["ok"], "rank 1 does not reproduce job 2: stop before spending more GPU time"
    G = np.random.default_rng(0).standard_normal((max(RANKS), len(mu[dom_layer])))
    rnd = G[0] / np.linalg.norm(G[0])
    ctrl = np.linalg.qr(np.vstack([subspace[dom_layer][:1], G[1:]]).T)[0].T  # row 0 = +-dom, then random axes
    for k in RANKS[1:]:
        confirm(f"rank{k}_random_axes", dom_layer, **ablate(ctrl[:k], dom_layer))
    confirm("random_ablate", dom_layer, **ablate(rnd, dom_layer))
    for l in dict.fromkeys(x for x in (best, dom_layer) if x in usable):
        confirm(f"aligned_ablate_L{l}", l, **ablate(aligned[l], l))
        for a in ALPHAS:
            confirm(f"aligned_steer_L{l}_{a:+g}", l, shift=a * dom[l]["gap"] * aligned[l])
    for l in dict.fromkeys(x for x in (best, dom_layer) if x is not None):
        for a in ALPHAS:
            confirm(f"random_steer_L{l}_{a:+g}", l, shift=a * dom[l]["gap"] * rnd)

    # 3. Loss framing: every analysis problem scored with a direction that never saw it.
    ids = np.array(cap(sets["analysis"]))
    folds = np.random.default_rng(0).permutation(len(ids)) % N_FOLDS
    base, cur = {}, {}
    for k in range(N_FOLDS):
        test, train = ids[folds == k].tolist(), set(ids[folds != k].tolist())
        d = fit_directions(out_dir, rows, train, [dom_layer])[0][dom_layer]
        batch = prompts(test, ("ambiguous", "uniform", "true"))
        base.update(evaluate(batch))
        cur.update(evaluate(batch, dom_layer, Q=d["d"][None], target=np.array([d["mu_uni"]])))
        print(f"{time.strftime('%H:%M')} frames fold {k}", flush=True)
    for name, res in (("frames_baseline", base), ("frames_ablate", cur)):
        problems.extend({"run": name, "problem_id": i, "condition": c, "p": round(v[0], 5), "logit": round(v[2], 4)} for (_, i, c), v in res.items())
    fr = {int(i): frame([o for o, _ in stim_by_id[f"c13k-{i}-true"]["B_true"]]) for i in ids}
    result["frames"] = {}
    for f in ("gain", "mixed", "loss"):
        sub = [i for i in fr if fr[i] == f]
        if sub:
            result["frames"][f] = summarise(base, cur, sub, stim_by_id, same)
            log(f"frame {f}", result["frames"][f])

    result["seconds"] = round(time.time() - t0)
    with (out_dir / "causal_extra_problems.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in problems)
    (out_dir / "causal_extra.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"done in {result['seconds']} s -> {out_dir / 'causal_extra.json'}", flush=True)


if __name__ == "__main__":
    main()
