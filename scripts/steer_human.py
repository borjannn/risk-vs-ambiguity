"""H3C-C (pre-registration Amendment 2, clarified in Amendment 3): steering toward the human value.

Reads the 452 blind human-comparison problems, so it refuses to run unless the amendments
(git tag `prereg-v2`) are in the checkout's history.

The intervention is job 2's steering (scripts/causal.py, imported unchanged): add
alpha * gap * d at the output of the job 2 layer, where d and gap are refitted identically on the
fit split (seed 1). Applied to the ambiguous, uniform and true versions of (i) the 452 choices13k
human-comparison problems and (ii) the 40 CPC18 games, both orders.

Per alpha in {-2, -1.5, -1, -0.5, 0, +0.5, +1} and benchmark:
  attitude          P_alpha(ambiguous) - P_0(uniform twin), i.e. against the UNSTEERED uniform
                    answer (Amendment 3); negative = aversion. 95% CI by bootstrap over problems.
  attitude_same_alpha  P_alpha(ambiguous) - P_alpha(uniform), reported only
  capability        A+B mass on the ambiguous version, and the share of `true` twins on which the
                    higher-EV option is chosen. Surgical = mass >= 0.9 and the share falls by at
                    most 10 points against alpha = 0 (the frozen rule).
Then:
  monotonic         Spearman rho(alpha, mean attitude) <= -0.9 (positive alpha widens the gap)
  reaches human     some surgical alpha's 95% CI contains the human value, or the human value lies
                    between the point estimates of two adjacent surgical alphas
  alpha_match       linear interpolation of the alpha at which the attitude equals the human value
                    (exploratory)

Writes outputs/<model>/steer_human.json.
Usage: uv run --group ml scripts/steer_human.py --model qwen [--model-path P] [--limit N]
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy import stats

from causal import Intervention, fit_directions, per_problem, run_prompts, split
from model_utils import (MODELS, ROOT, STIMULI, answer_token_ids, build_prompt_texts, decoder_layers, load_model,
                         output_dir, problem_sets, read_jsonl)

ALPHAS = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0)
HUMAN = ROOT / "results" / "human_residuals.json"
N_BOOT = 2000
MIN_MASS, MAX_EV_DROP = 0.9, 0.10
rng = np.random.default_rng(0)


def boot_ci(x):
    x = np.asarray(x, dtype=float)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return [round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])]


def measure(cur, base, ds, ids, stim_by_id, uni):
    amb = np.array([cur[(ds, i, "ambiguous")][0] for i in ids])
    u0 = np.array([base[(ds, i, uni(ds, i))][0] for i in ids])
    ua = np.array([cur[(ds, i, uni(ds, i))][0] for i in ids])
    t = [i for i in ids if (ds, i, "true") in cur]
    ev = np.array([stim_by_id[f"{ds}-{i}-true"]["ev_B_true"] - stim_by_id[f"{ds}-{i}-true"]["ev_A"] for i in t])
    p_true = np.array([cur[(ds, i, "true")][0] for i in t])
    keep = ev != 0  # equal-EV twins have no higher-EV option
    return {
        "attitude": round(float((amb - u0).mean()), 4), "attitude_ci95": boot_ci(amb - u0),
        "attitude_same_alpha": round(float((amb - ua).mean()), 4),
        "mass_ambiguous": round(float(np.mean([cur[(ds, i, "ambiguous")][1] for i in ids])), 4),
        "true_higher_ev_share": round(float(((p_true > 0.5) == (ev > 0))[keep].mean()), 4) if keep.any() else None,
    }


def assess(curve, human_value):
    alphas = [c["alpha"] for c in curve]
    att = [c["attitude"] for c in curve]
    rho = float(stats.spearmanr(alphas, att).statistic) if len(set(att)) > 1 else float("nan")  # flat curve: undefined
    base = next(c for c in curve if c["alpha"] == 0.0)
    for c in curve:
        drop = (base["true_higher_ev_share"] or 0) - (c["true_higher_ev_share"] or 0)
        c["surgical"] = bool(c["mass_ambiguous"] >= MIN_MASS and drop <= MAX_EV_DROP)
    surg = [c for c in curve if c["surgical"]]
    in_ci = [c["alpha"] for c in surg if c["attitude_ci95"][0] <= human_value <= c["attitude_ci95"][1]]
    between = [(a["alpha"], b["alpha"]) for a, b in zip(surg, surg[1:])
               if min(a["attitude"], b["attitude"]) <= human_value <= max(a["attitude"], b["attitude"])]
    match = None
    for a, b in zip(curve, curve[1:]):
        lo, hi = sorted((a["attitude"], b["attitude"]))
        if lo <= human_value <= hi and a["attitude"] != b["attitude"]:
            match = round(a["alpha"] + (human_value - a["attitude"]) * (b["alpha"] - a["alpha"]) / (b["attitude"] - a["attitude"]), 3)
            break
    return {"human_value": human_value, "spearman_alpha_attitude": None if np.isnan(rho) else round(rho, 4),
            "monotonic": bool(rho <= -0.9),
            "surgical_alphas_with_human_in_ci": in_ci, "adjacent_surgical_alphas_bracketing_human": between,
            "reaches_human": bool(in_ci or between), "alpha_match_interpolated_exploratory": match}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--model-path")
    ap.add_argument("--out", help="run directory with job 1's cache and job 2's causal.json (default outputs/<model>)")
    ap.add_argument("--limit", type=int, help="cap problems per benchmark (smoke tests)")
    ap.add_argument("--allow-unfrozen", action="store_true", help="smoke tests only: skip the amendment check")
    args = ap.parse_args()
    if not args.allow_unfrozen:
        frozen = os.environ.get("PREREG_CHECKED") == "1" or subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "prereg-v2", "HEAD"]).returncode == 0
        assert frozen, "the amendments (tag prereg-v2) are not in this checkout's history; the 452 stay blind"
    out_dir = Path(args.out) if args.out else output_dir(args.model)
    layer = int(json.loads((out_dir / "causal.json").read_text())["selected_layer"])

    rows = read_jsonl(STIMULI)
    stim_by_id = {r["stim_id"]: r for r in rows}
    same = {(r["dataset"], r["problem_id"]) for r in rows if r["source_amb"] and r["uniform_equals_true"]}
    uni = lambda ds, i: "true" if (ds, i) in same else "uniform"
    human = json.loads(HUMAN.read_text())
    bench = {"c13k": sorted(problem_sets(rows)["blind"]),
             "cpc18": sorted(h["problem_id"] for h in human["problems"] if h["dataset"] == "cpc18")}
    bench = {ds: [i for i in ids if f"{ds}-{i}-ambiguous" in stim_by_id] for ds, ids in bench.items()}
    if args.limit:
        bench = {ds: ids[: args.limit] for ds, ids in bench.items()}

    spec = MODELS[args.model]
    tok, model, info = load_model(args.model_path or spec["hf_id"], spec)
    a_ids, b_ids = answer_token_ids(tok)
    sets = problem_sets(rows)
    dirs, n_a, n_u = fit_directions(out_dir, rows, split(sets["analysis"])["fit"], [layer])
    print(f"layer {layer}: direction from {n_a} ambiguous / {n_u} uniform prompts, gap {dirs[layer]['gap']:.3f}", flush=True)

    stims = [stim_by_id[f"{ds}-{i}-{c}"] for ds, ids in bench.items() for i in ids
             for c in ("ambiguous", "true") + (() if (ds, i) in same else ("uniform",))]
    texts = build_prompt_texts(tok, stims)
    enc = [tok(t, add_special_tokens=False)["input_ids"] for _, _, t in texts]
    hooks = Intervention(model, decoder_layers(model))

    def evaluate(alpha):
        hooks.set(None if alpha == 0 else {"kind": "steer", "layer": layer, "alpha": alpha}, dirs)
        try:
            return per_problem(texts, *run_prompts(model, enc, a_ids, b_ids))
        finally:
            hooks.clear()

    t0 = time.time()
    base = evaluate(0.0)
    curves = {ds: [] for ds in bench}
    for alpha in ALPHAS:
        cur = base if alpha == 0 else evaluate(alpha)
        for ds, ids in bench.items():
            entry = {"alpha": alpha, **measure(cur, base, ds, ids, stim_by_id, uni)}
            curves[ds].append(entry)
            print(f"{time.strftime('%H:%M')} {ds} alpha {alpha:+}: attitude {entry['attitude']} {entry['attitude_ci95']}, "
                  f"mass {entry['mass_ambiguous']}, higher-EV {entry['true_higher_ev_share']}", flush=True)
    result = {"model": args.model, "confirmatory": args.model in ("qwen", "gemma"), "meta": info, "layer": layer,
              "direction_gap": round(dirs[layer]["gap"], 4), "problems": {ds: len(v) for ds, v in bench.items()},
              "curves": curves,
              "assessment": {ds: assess(curves[ds], human["summary"][ds]["mean"]) for ds in bench}}
    a = result["assessment"]
    mono = all(v["monotonic"] for v in a.values())
    reach = sum(v["reaches_human"] for v in a.values())
    result["verdict"] = ("not monotonic" if not mono else "monotonic and reaches the human value on both benchmarks" if reach == 2
                         else "monotonic, reaches it on one" if reach == 1 else "monotonic but cannot reach it surgically")
    result["seconds"] = round(time.time() - t0)
    (out_dir / "steer_human.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"verdict": result["verdict"], **a}, indent=2))
    print(f"done in {result['seconds']} s -> {out_dir / 'steer_human.json'}", flush=True)


if __name__ == "__main__":
    main()
