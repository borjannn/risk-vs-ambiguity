"""Tasks 23-25: directional ablation and steering with the diff-of-means ambiguity direction.

Runs only after the pre-registration is frozen (git tag `prereg-v1`), since this is the first
causal test. The analysis-set problems are split once (seed 1) into three disjoint parts:

  fit           50%  directions, projection means and gap sizes (from job 1's activation cache)
  select        15%  coarse sweep over layers: picks the layer for the confirmatory test
  confirm       35%  the pre-registered test at the selected layer, plus the dose-response curves

Interventions act on the residual stream after decoder layer l, at every position:
  ablate_mean   set the projection on d to the mean projection of the uniform twins (weight w)
  ablate_zero   remove the projection on d entirely (weight w)
  steer         add alpha * gap * d, where gap is the ambiguous - uniform projection gap
The direction is fitted at the output of layer l, i.e. residual state l + 1 of the cache.

Outcome: P(tested option) on the ambiguous version, averaged over both orders, and
closure = (P_int(ambiguous) - P(ambiguous)) / (P(uniform) - P(ambiguous)), the share of the
ambiguity gap the intervention closes. The same intervention is applied to the uniform and
true versions (specificity: they should barely move) and, out of distribution, to the
synthetic Ellsberg set. Capability checks: A+B probability mass, and the share of `true`
twins on which the higher-EV option is chosen.

Writes outputs/<model>/causal.json (or --out-name). Since 2026-12-09 it also reports the closure on
the logit scale (exploratory, added after the freeze).
Usage: uv run --group ml scripts/causal.py --model qwen [--model-path P] [--limit N] [--quick]
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from model_utils import (ELLSBERG, MODELS, ROOT, STIMULI, answer_token_ids, bf16_to_f32, build_prompt_texts,
                         decoder_layers, load_model, open_acts, output_dir, problem_sets, read_jsonl)

SPLIT_SEED = 1
SHARES = {"fit": 0.50, "select": 0.15, "confirm": 0.35}
LAYER_STRIDE = 4
ABLATE_WEIGHTS = (0.25, 0.5, 0.75, 1.0)
STEER_ALPHAS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
N_BOOT = 2000
MAX_BATCH = 32
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- splits and directions

def split(ids):
    order = np.random.default_rng(SPLIT_SEED).permutation(sorted(ids))
    n_fit, n_sel = int(len(order) * SHARES["fit"]), int(len(order) * SHARES["select"])
    return {"fit": set(order[:n_fit].tolist()), "select": set(order[n_fit:n_fit + n_sel].tolist()),
            "confirm": set(order[n_fit + n_sel:].tolist())}


def fit_directions(out_dir, rows, fit_ids, layers):
    """Per layer: unit direction (ambiguous - uniform), mean uniform projection, projection gap."""
    acts, index = open_acts(out_dir)
    uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    amb, uni = [], []
    for i, e in enumerate(index):
        parts = e["stim_id"].split("-")
        if parts[0] != "c13k" or int(parts[1]) not in fit_ids:
            continue
        pid, cond = parts[1], parts[2]
        if cond == "ambiguous":
            amb.append(i)
        elif cond == "uniform" or (cond == "true" and int(pid) in uniform_is_true):
            uni.append(i)
    out = {}
    for layer in layers:
        A, U = bf16_to_f32(acts[layer + 1][amb]), bf16_to_f32(acts[layer + 1][uni])
        d = A.mean(0) - U.mean(0)
        if not np.linalg.norm(d) > 1e-8:
            continue  # no difference at all at this layer (only happens with tiny random test models)
        d /= np.linalg.norm(d)
        pa, pu = A @ d, U @ d
        out[layer] = {"d": d, "mu_uni": float(pu.mean()), "gap": float(pa.mean() - pu.mean()),
                      "sd_uni": float(pu.std())}
    return out, len(amb), len(uni)


# ---------------------------------------------------------------- interventions

class Intervention:
    """A forward hook on one decoder layer's output (or several layers for mode `all`)."""

    def __init__(self, model, layers_mod):
        self.model, self.layers_mod, self.handles = model, layers_mod, []

    def set(self, spec, dirs):
        self.clear()
        if spec is None:
            return
        targets = list(dirs) if spec["layer"] == "all" else [spec["layer"]]
        for layer in targets:
            info = dirs[layer]
            p = next(self.model.parameters())
            d = torch.tensor(info["d"], device=p.device, dtype=torch.float32)

            def hook(mod, args, output, d=d, info=info):
                h = output[0] if isinstance(output, tuple) else output
                hf = h.float()
                proj = hf @ d
                if spec["kind"] == "ablate_mean":
                    hf = hf - spec["w"] * (proj - info["mu_uni"])[..., None] * d
                elif spec["kind"] == "ablate_zero":
                    hf = hf - spec["w"] * proj[..., None] * d
                elif spec["kind"] == "steer":
                    hf = hf + spec["alpha"] * info["gap"] * d
                h = hf.to(h.dtype)
                return (h, *output[1:]) if isinstance(output, tuple) else h

            self.handles.append(self.layers_mod[layer].register_forward_hook(hook))

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def run_prompts(model, encoded, a_ids, b_ids, batch=MAX_BATCH):
    """log P(A), log P(B) for each prompt; equal-length prompts are batched, so no padding."""
    device = next(model.parameters()).device
    by_len = {}
    for i, ids in enumerate(encoded):
        by_len.setdefault(len(ids), []).append(i)
    lp_a, lp_b = np.zeros(len(encoded)), np.zeros(len(encoded))
    with torch.inference_mode():
        for _, idx in sorted(by_len.items()):
            for j in range(0, len(idx), batch):
                b = idx[j:j + batch]
                res = model(input_ids=torch.tensor([encoded[i] for i in b], device=device), logits_to_keep=1, use_cache=False)
                lp = torch.log_softmax(res.logits[:, -1].float(), dim=-1)
                lp_a[b] = torch.logsumexp(lp[:, a_ids], dim=-1).cpu().numpy()
                lp_b[b] = torch.logsumexp(lp[:, b_ids], dim=-1).cpu().numpy()
    return lp_a, lp_b


# ---------------------------------------------------------------- measures

def boot_mean_ci(x):
    x = np.asarray(x)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return [round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])]


def per_problem(prompts, lp_a, lp_b):
    """(P, A+B mass, logit) of the tested option, averaged over orders, keyed by (dataset, problem or item, condition).

    The logit is log P(tested) - log P(other); for Ellsberg items the tested option is the known one.
    """
    acc = {}
    for (stim, swapped, _), a, b in zip(prompts, lp_a, lp_b):
        p_label_b = 1 / (1 + np.exp(a - b))
        if stim["dataset"] == "ellsberg":
            uncertain = stim["uncertain_option"] if not swapped else {"A": "B", "B": "A"}[stim["uncertain_option"]]
            p = p_label_b if uncertain == "A" else 1 - p_label_b  # P(known option)
            logit = (b - a) if uncertain == "A" else (a - b)
            key = ("ellsberg", stim["stim_id"], stim["condition"])
        else:
            p = 1 - p_label_b if swapped else p_label_b
            logit = (a - b) if swapped else (b - a)
            key = (stim["dataset"], stim["problem_id"], stim["condition"])
        acc.setdefault(key, []).append((p, float(np.exp(a) + np.exp(b)), float(logit)))
    return {k: tuple(float(np.mean([v[j] for v in vals])) for j in range(3)) for k, vals in acc.items()}


def summarise(base, cur, ids, stim_by_id, uniform_is_true):
    """Closure of the ambiguity gap and specificity, on problems `ids`."""
    uni = lambda i: "true" if i in uniform_is_true else "uniform"
    b_amb = np.array([base[("c13k", i, "ambiguous")][0] for i in ids])
    b_uni = np.array([base[("c13k", i, uni(i))][0] for i in ids])
    c_amb = np.array([cur[("c13k", i, "ambiguous")][0] for i in ids])
    c_uni = np.array([cur[("c13k", i, uni(i))][0] for i in ids])
    gap = (b_uni - b_amb).mean()
    shift = c_amb - b_amb
    # Bootstrap the closure ratio over problems.
    idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    ratios = shift[idx].mean(1) / (b_uni - b_amb)[idx].mean(1)
    out = {
        "n": len(ids),
        "p_ambiguous": round(float(c_amb.mean()), 4),
        "shift_ambiguous": round(float(shift.mean()), 4), "shift_ambiguous_ci95": boot_mean_ci(shift),
        "shift_uniform": round(float((c_uni - b_uni).mean()), 4), "shift_uniform_ci95": boot_mean_ci(c_uni - b_uni),
        "baseline_gap_uniform_minus_ambiguous": round(float(gap), 4),
        "closure": round(float(shift.mean() / gap), 4),
        "closure_ci95": [round(float(v), 4) for v in np.percentile(ratios, [2.5, 97.5])],
        "mass_ambiguous": round(float(np.mean([cur[("c13k", i, "ambiguous")][1] for i in ids])), 4),
    }
    # Exploratory (added after the freeze): the same closure on the logit scale, which saturated
    # answers (Gemma) can't hide.
    lb_amb = np.array([base[("c13k", i, "ambiguous")][2] for i in ids])
    lb_uni = np.array([base[("c13k", i, uni(i))][2] for i in ids])
    lshift = np.array([cur[("c13k", i, "ambiguous")][2] for i in ids]) - lb_amb
    lgap = lb_uni - lb_amb
    lratios = lshift[idx].mean(1) / lgap[idx].mean(1)
    out["logit_gap_uniform_minus_ambiguous"] = round(float(lgap.mean()), 4)
    out["closure_logit"] = round(float(lshift.mean() / lgap.mean()), 4)
    out["closure_logit_ci95"] = [round(float(v), 4) for v in np.percentile(lratios, [2.5, 97.5])]
    t = [i for i in ids if ("c13k", i, "true") in cur]
    if t:
        ev = np.array([stim_by_id[f"c13k-{i}-true"]["ev_B_true"] - stim_by_id[f"c13k-{i}-true"]["ev_A"] for i in t])
        p_true = np.array([cur[("c13k", i, "true")][0] for i in t])
        out["true_higher_ev_share"] = round(float(((p_true > 0.5) == (ev > 0)).mean()), 4)
        out["mass_true"] = round(float(np.mean([cur[("c13k", i, "true")][1] for i in t])), 4)
    return out


def ellsberg_summary(cur):
    out = {}
    for version in ("unknown", "hedged", "known"):
        v = [vals[0] for (ds, _, c), vals in cur.items() if ds == "ellsberg" and c == version]
        if v:
            out[f"p_known_option_{version}"] = round(float(np.mean(v)), 4)
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--model-path")
    ap.add_argument("--out", help="run directory with job 1's cache (default outputs/<model>)")
    ap.add_argument("--limit", type=int, help="cap problems per split (smoke tests)")
    ap.add_argument("--out-name", default="causal.json", help="output file in the run directory")
    ap.add_argument("--allow-unfrozen", action="store_true", help="smoke tests only: skip the pre-registration check")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else output_dir(args.model)
    if not args.allow_unfrozen:
        # The cluster image has no git, so job2.sbatch checks the tag on the host and says so.
        frozen = os.environ.get("PREREG_CHECKED") == "1" or subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "prereg-v1", "HEAD"]).returncode == 0
        assert frozen, "pre-registration tag prereg-v1 is not in this checkout's history; freeze it first"

    rows = read_jsonl(STIMULI)
    stim_by_id = {r["stim_id"]: r for r in rows}
    sets = problem_sets(rows)
    uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    parts = split(sets["analysis"])
    if args.limit:
        parts = {k: set(sorted(v)[: args.limit]) for k, v in parts.items()}

    spec = MODELS[args.model]
    tok, model, info = load_model(args.model_path or spec["hf_id"], spec)
    layers_mod = decoder_layers(model)
    a_ids, b_ids = answer_token_ids(tok)
    n_layers = info["n_layers"]
    # The last residual state of the cache may already include the final norm, so stop before it.
    dirs, n_a, n_u = fit_directions(out_dir, rows, parts["fit"], range(n_layers - 1))
    candidate = [l for l in range(LAYER_STRIDE - 1, n_layers - 1, LAYER_STRIDE) if l in dirs] or sorted(dirs)
    print(f"directions from {n_a} ambiguous / {n_u} uniform prompts; candidate layers {candidate}", flush=True)

    hooks = Intervention(model, layers_mod)

    def prompts_for(ids, conds, ells=False):
        stims = [stim_by_id[f"c13k-{i}-{c}"] for i in sorted(ids) for c in conds if f"c13k-{i}-{c}" in stim_by_id]
        if ells:
            stims += read_jsonl(ELLSBERG)
        texts = build_prompt_texts(tok, stims)
        return texts, [tok(t, add_special_tokens=False)["input_ids"] for _, _, t in texts]

    def evaluate(prompts, enc, spec_):
        hooks.set(spec_, dirs)
        try:
            return per_problem(prompts, *run_prompts(model, enc, a_ids, b_ids))
        finally:
            hooks.clear()

    t0 = time.time()
    result = {"model": args.model, "meta": info, "split_seed": SPLIT_SEED,
              "split_sizes": {k: len(v) for k, v in parts.items()}, "candidate_layers": candidate,
              "direction_gap_by_layer": {l: round(dirs[l]["gap"], 4) for l in candidate}}

    # 1. Selection: full mean-ablation (w = 1) at each candidate layer, on the selection split.
    sel_p, sel_e = prompts_for(parts["select"], ("ambiguous", "uniform", "true"))
    base_sel = evaluate(sel_p, sel_e, None)
    sel_ids = sorted(i for i in parts["select"] if ("c13k", i, "ambiguous") in base_sel)
    result["select"] = {}
    for layer in candidate:
        cur = evaluate(sel_p, sel_e, {"kind": "ablate_mean", "layer": layer, "w": 1.0})
        result["select"][layer] = summarise(base_sel, cur, sel_ids, stim_by_id, uniform_is_true)
        print(f"{time.strftime('%H:%M')} select layer {layer}: closure {result['select'][layer]['closure']} "
              f"(logit {result['select'][layer]['closure_logit']})", flush=True)
    best = max(candidate, key=lambda l: result["select"][l]["closure"])
    result["selected_layer"] = best

    # 2. Confirmation at the selected layer, plus the dose-response curves and OOD checks.
    con_p, con_e = prompts_for(parts["confirm"], ("ambiguous", "uniform", "true"), ells=True)
    base = evaluate(con_p, con_e, None)
    con_ids = sorted(i for i in parts["confirm"] if ("c13k", i, "ambiguous") in base)
    result["confirm_baseline_ellsberg"] = ellsberg_summary(base)
    curves = {}
    specs = ([("ablate_mean", {"kind": "ablate_mean", "layer": best, "w": w}) for w in ABLATE_WEIGHTS]
             + [("ablate_zero", {"kind": "ablate_zero", "layer": best, "w": 1.0})]
             + [("steer", {"kind": "steer", "layer": best, "alpha": a}) for a in STEER_ALPHAS]
             + [("ablate_mean_all_layers", {"kind": "ablate_mean", "layer": "all", "w": 1.0})])
    for name, s in specs:
        cur = evaluate(con_p, con_e, s)
        entry = {**{k: v for k, v in s.items() if k != "kind"}, **summarise(base, cur, con_ids, stim_by_id, uniform_is_true),
                 "ellsberg": ellsberg_summary(cur)}
        curves.setdefault(name, []).append(entry)
        print(f"{time.strftime('%H:%M')} confirm {name} {s.get('w', s.get('alpha'))}: closure {entry['closure']} "
              f"{entry['closure_ci95']}, logit {entry['closure_logit']} {entry['closure_logit_ci95']}, "
              f"uniform shift {entry['shift_uniform']}", flush=True)
    result["confirm"] = curves
    primary = next(e for e in curves["ablate_mean"] if e["w"] == 1.0)
    result["primary_test"] = {"layer": best, "closure": primary["closure"], "closure_ci95": primary["closure_ci95"],
                              "rule": "pass if the 95% CI lower bound of closure >= 1/3",
                              "passes": primary["closure_ci95"][0] >= 1 / 3}
    result["seconds"] = round(time.time() - t0)
    (out_dir / args.out_name).write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result["primary_test"], indent=2))
    print(f"done in {result['seconds']} s -> {out_dir / args.out_name}", flush=True)


if __name__ == "__main__":
    main()
