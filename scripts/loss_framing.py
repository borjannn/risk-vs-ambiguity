"""Task 28, behavioral part: the ambiguity gap by gain / mixed / loss frame (exploratory).

Design in EXPLORATORY_DESIGNS.md. Frame by Option B's outcomes: gain (none negative), loss (none
positive), mixed (both signs). Analysis set only: the pilot and the 452 blind human-comparison
problems are dropped by ID before anything is computed. Answers are averaged over both orders.

A low baseline P(uniform) leaves less room for avoidance, so two checks accompany the raw gap:
the logit gap, and the loss-minus-gain difference after matching on the baseline (each loss
problem against the gain problems whose baseline logit is within CALIPER; mean of the matches).

Writes results/loss_framing.json.
Usage: uv run scripts/loss_framing.py
"""

import json

import numpy as np

from model_utils import ROOT, STIMULI, problem_sets, read_jsonl

MODELS = ("qwen", "gemma", "llama", "qwen35", "qwen35base")
CALIPER = 0.5  # logits, as a multiple of the SD of the baseline logit over all analysis problems
N_BOOT = 2000
rng = np.random.default_rng(0)


def ci(samples):
    return [round(float(v), 4) for v in np.nanpercentile(samples, [2.5, 97.5])]


def summary(x):
    x = np.asarray(x, dtype=float)
    return {"mean": round(float(x.mean()), 4), "ci95": ci(x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)), "n": len(x)}


def frame(outcomes):
    if min(outcomes) >= 0:
        return "gain"
    return "loss" if max(outcomes) <= 0 else "mixed"


def matched_difference(gap, base, loss, gain, width):
    """Mean over loss problems of (own gap - mean gap of gain problems with a similar baseline)."""
    near = np.abs(base[loss][:, None] - base[gain][None, :]) <= width
    has = near.any(1)
    if not has.any():
        return np.nan, 0
    w = near[has] / near[has].sum(1, keepdims=True)
    return float((gap[loss][has] - w @ gap[gain]).mean()), int(has.sum())


def main():
    rows = read_jsonl(STIMULI)
    keep = problem_sets(rows)["analysis"]
    stim = {(r["problem_id"], r["condition"]): r for r in rows if r["dataset"] == "c13k" and r["problem_id"] in keep}
    same = {i for (i, _), r in stim.items() if r["uniform_equals_true"]}
    frames = {i: frame([o for o, p in stim[(i, "true")]["B_true"]]) for i in keep}
    out = {"frames": {f: sum(v == f for v in frames.values()) for f in ("gain", "mixed", "loss")}, "caliper_sd": CALIPER, "models": {}}
    print(out["frames"])
    for m in MODELS:
        p, lg = {}, {}
        for r in read_jsonl(ROOT / "data" / "local" / m / "records.jsonl"):
            if r["dataset"] != "c13k" or r["problem_id"] not in keep or r["condition"] not in ("ambiguous", "uniform", "true"):
                continue
            a, b = (lp for _, lp in r["top_logprobs"])
            x = a - b if r["swapped"] else b - a  # log-odds of the tested option (original B)
            for c in [r["condition"]] + (["uniform"] if r["condition"] == "true" and r["problem_id"] in same else []):
                p.setdefault((r["problem_id"], c), []).append(1 / (1 + np.exp(-x)))
                lg.setdefault((r["problem_id"], c), []).append(x)
        ids = sorted(keep)
        assert all(len(p[(i, c)]) == 2 for i in ids for c in ("ambiguous", "uniform"))
        get = lambda d, c: np.array([np.mean(d[(i, c)]) for i in ids])
        gap, lgap = get(p, "ambiguous") - get(p, "uniform"), get(lg, "ambiguous") - get(lg, "uniform")
        base_p, base = get(p, "uniform"), get(lg, "uniform")
        fr = np.array([frames[i] for i in ids])
        idx = {f: np.flatnonzero(fr == f) for f in ("gain", "mixed", "loss")}
        res = {f: {"gap": summary(gap[k]), "logit_gap": summary(lgap[k]), "baseline_p_uniform": round(float(base_p[k].mean()), 4)}
               for f, k in idx.items()}
        width = CALIPER * base.std()
        for name, g in (("gap", gap), ("logit_gap", lgap)):
            boots_raw, boots_match = [], []
            for _ in range(N_BOOT):
                l, k = rng.choice(idx["loss"], len(idx["loss"])), rng.choice(idx["gain"], len(idx["gain"]))
                boots_raw.append(g[l].mean() - g[k].mean())
                boots_match.append(matched_difference(g, base, l, k, width)[0])
            d, n = matched_difference(g, base, idx["loss"], idx["gain"], width)
            res[f"loss_minus_gain_{name}"] = {
                "raw": round(float(g[idx["loss"]].mean() - g[idx["gain"]].mean()), 4), "raw_ci95": ci(boots_raw),
                "baseline_matched": round(d, 4), "baseline_matched_ci95": ci(boots_match), "loss_problems_matched": n}
        out["models"][m] = res
        print(m, *(f"{f} {100 * res[f]['gap']['mean']:.1f} {[round(100 * c, 1) for c in res[f]['gap']['ci95']]} "
                   f"logit {res[f]['logit_gap']['mean']:.2f} base {res[f]['baseline_p_uniform']:.2f}" for f in idx),
              res["loss_minus_gain_gap"], res["loss_minus_gain_logit_gap"], sep="\n   ")
    (ROOT / "results" / "loss_framing.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
