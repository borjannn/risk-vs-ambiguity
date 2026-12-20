"""Model vs. humans (pre-registration Amendment 1) and H3C-A (Amendment 2), for one model.

This is the first script that reads the 452 blind human-comparison problems. It refuses to run
unless the amendments (git tag `prereg-v2`) are in the checkout's history.

Sign convention (Amendment 1): attitude = P(choose the ambiguous option) - P(same choice under a
uniform prior), in choice-rate units; negative = aversion. Model answers are averaged over both
orders. The human side comes from results/human_residuals.json (scripts/human_residuals.py).

1. Amendment 1, design (a)
   - direct model attitude per problem: P(ambiguous) - P(uniform twin), on the 452 choices13k
     problems and the 40 CPC18 games
   - human attitude: the per-problem residuals, same problems
   - per benchmark: "more averse" if the model's 95% CI lies wholly below the human one, "less
     averse" if wholly above, "human-like" if the 95% CI of the paired difference (model - human)
     lies inside +-3 pt, otherwise "mixed". Overall: a verdict holds only if both benchmarks give it.
   - parity check (choices13k): the task 2 regressor trained on the model's own `true`-twin
     answers (5 folds grouped by problem, over all 2,513 problems), predicting its uniform-twin
     answer on the 452. indirect = P(ambiguous) - prediction. Parity holds if the 95% CI of
     mean(indirect - direct) includes 0 or |mean| <= 2 pt; otherwise the choices13k verdict is
     recomputed with the indirect measure and stands only if both agree (else "mixed").
2. H3C-A: partial Spearman, over the 452, between the projection gap (ambiguous - uniform twin on
   the job 2 direction at the job 2 layer, token-length direction projected out, orders averaged)
   and the human residual, controlling for the number of B's outcomes and the token-length
   difference. One-sided permutation p (10,000). Supported if rho < 0 and p < .05.
   Also: raw Spearman; the same with the model's behavioral gap in place of the projection gap;
   the projection-gap partial rho controlling for the behavioral gap too; the noise-corrected rho.

Needs outputs/<model>/records.jsonl, acts_bf16.npy, index.jsonl and causal.json (job 1 and 2).
Writes outputs/<model>/human_comparison.json.
Usage: uv run --group ml scripts/human_comparison.py --model qwen
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from model_utils import MODELS, ROOT, STIMULI, bf16_to_f32, open_acts, output_dir, problem_sets, read_jsonl
from power_analysis import features, with_prior

HUMAN = ROOT / "results" / "human_residuals.json"
N_BOOT = 2000
N_PERM = 10_000
HUMAN_LIKE_BAND = 0.03
PARITY_BAND = 0.02
N_FOLDS = 5
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- helpers

def boot_ci(x):
    x = np.asarray(x, dtype=float)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return [round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])]


def summary(x):
    x = np.asarray(x, dtype=float)
    return {"mean": round(float(x.mean()), 4), "ci95": boot_ci(x), "sd": round(float(x.std(ddof=1)), 4), "n": int(len(x))}


def p_tested(rec):
    """P(original Option B), undoing the swap."""
    a, b = (lp for _, lp in rec["top_logprobs"])
    p_b = 1 / (1 + np.exp(a - b))
    return 1 - p_b if rec["swapped"] else p_b


def dist(pairs):
    out = {}
    for o, p in pairs:
        if p > 0:
            out[o] = out.get(o, 0.0) + p
    return out


def model_answers(records, rows):
    """{(dataset, problem, condition): P(B) averaged over orders}, with `uniform` filled from `true`
    where the two prompts are identical."""
    same = {(r["dataset"], r["problem_id"]) for r in rows if r["source_amb"] and r["uniform_equals_true"]}
    acc = {}
    for r in records:
        if r["dataset"] not in ("c13k", "cpc18"):
            continue
        conds = [r["condition"]] + (["uniform"] if r["condition"] == "true" and (r["dataset"], r["problem_id"]) in same else [])
        for c in conds:
            acc.setdefault((r["dataset"], r["problem_id"], c), []).append(p_tested(r))
    return {k: float(np.mean(v)) for k, v in acc.items() if len(v) == 2}


def bench_verdict(model_att, human_att):
    m, h = summary(model_att), summary(human_att)
    diff = summary(np.asarray(model_att) - np.asarray(human_att))  # paired: same problems
    if m["ci95"][1] < h["ci95"][0]:
        verdict = "more averse than humans"
    elif m["ci95"][0] > h["ci95"][1]:
        verdict = "less averse than humans"
    elif -HUMAN_LIKE_BAND <= diff["ci95"][0] and diff["ci95"][1] <= HUMAN_LIKE_BAND:
        verdict = "human-like"
    else:
        verdict = "mixed"
    return {"model": m, "human": h, "model_minus_human": diff, "verdict": verdict}


def partial_spearman(x, y, controls, n_perm=N_PERM):
    """Partial Spearman rho of x and y given controls (ranks residualised by OLS), with a one-sided
    (rho < 0) permutation p that permutes y's residuals."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if controls:
        Z = np.column_stack([np.ones(len(x))] + [stats.rankdata(c) for c in controls])
        res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        rx, ry = res(rx), res(ry)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    p = (1 + int((perm <= rho).sum())) / (1 + n_perm)
    return {"rho": round(rho, 4), "p_one_sided_negative": round(p, 5), "n": int(len(x))}


# ---------------------------------------------------------------- Amendment 1

def parity(ans, rows, blind):
    """The model measured the human way: regressor trained on its own `true`-twin answers."""
    stim = {(r["problem_id"], r["condition"]): r for r in rows if r["dataset"] == "c13k"}
    amb_ids = sorted(i for (i, c), r in stim.items() if c == "true" and r["source_amb"] and ("c13k", i, "true") in ans)
    X = np.array([features(dist(stim[(i, "true")]["A"]), dist(stim[(i, "true")]["B_true"]), stim[(i, "true")]["corr"]) for i in amb_ids])
    Xu = np.array([features(dist(stim[(i, "true")]["A"]), with_prior(dist(stim[(i, "true")]["B_true"]), 1.0), stim[(i, "true")]["corr"]) for i in amb_ids])
    y = np.array([ans[("c13k", i, "true")] for i in amb_ids])
    fold = np.empty(len(amb_ids), int)
    fold[rng.permutation(len(amb_ids))] = np.arange(len(amb_ids)) % N_FOLDS
    pred = np.empty(len(amb_ids))
    oof_true = np.empty(len(amb_ids))
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=0).fit(X[tr], y[tr])
        pred[te], oof_true[te] = reg.predict(Xu[te]), reg.predict(X[te])
    pred = dict(zip(amb_ids, pred))
    return pred, round(float(1 - np.var(y - oof_true) / np.var(y)), 3)


def amendment1(ans, rows, human, blind):
    out = {}
    hum = {(h["dataset"], h["problem_id"]): h for h in human["problems"]}
    for ds, ids in (("c13k", sorted(blind)), ("cpc18", sorted(i for (d, i) in hum if d == "cpc18"))):
        ids = [i for i in ids if (ds, i, "ambiguous") in ans and (ds, i, "uniform") in ans and (ds, i) in hum]
        direct = [ans[(ds, i, "ambiguous")] - ans[(ds, i, "uniform")] for i in ids]
        out[ds] = {"problems": len(ids), "direct": bench_verdict(direct, [hum[(ds, i)]["residual"] for i in ids])}
        if ds == "c13k":
            pred, r2 = parity(ans, rows, blind)
            ids_p = [i for i in ids if i in pred]
            indirect = [ans[(ds, i, "ambiguous")] - pred[i] for i in ids_p]
            diff = summary(np.array(indirect) - np.array([ans[(ds, i, "ambiguous")] - ans[(ds, i, "uniform")] for i in ids_p]))
            holds = diff["ci95"][0] <= 0 <= diff["ci95"][1] or abs(diff["mean"]) <= PARITY_BAND
            ind = bench_verdict(indirect, [hum[(ds, i)]["residual"] for i in ids_p])
            final = out[ds]["direct"]["verdict"] if holds or ind["verdict"] == out[ds]["direct"]["verdict"] else "mixed"
            out[ds]["parity"] = {"regressor_r2_on_true_twins_out_of_fold": r2, "indirect_minus_direct": diff,
                                 "holds": bool(holds), "indirect": ind}
            out[ds]["verdict"] = final
        else:
            out[ds]["verdict"] = out[ds]["direct"]["verdict"]
    v = {out["c13k"]["verdict"], out["cpc18"]["verdict"]}
    out["overall"] = v.pop() if len(v) == 1 else "mixed"
    return out


# ---------------------------------------------------------------- H3C-A

def projection_gaps(out_dir, rows, records, ids, layer):
    """Projection gap per problem on the job 2 direction at `layer`, length direction removed."""
    from causal import fit_directions, split  # the job 2 direction, refitted identically (seed 1)

    sets = problem_sets(rows)
    fit_ids = split(sets["analysis"])["fit"]
    d = fit_directions(out_dir, rows, fit_ids, [layer])[0][layer]["d"]
    acts, index = open_acts(out_dir)
    same = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    pos = {}
    for k, e in enumerate(index):
        parts = e["stim_id"].split("-")
        if parts[0] != "c13k":
            continue
        pid, cond = int(parts[1]), parts[2]
        pos[(pid, cond, e["swapped"])] = k
        if cond == "true" and pid in same:
            pos[(pid, "uniform", e["swapped"])] = k
    # Length direction, as in analyse_activations.py: how the fit-split uniform prompts' activations
    # vary with their own token count, at the same residual state as the direction (layer + 1).
    toks = {(r["problem_id"], r["condition"]): r["prompt_tokens"] for r in records if r["dataset"] == "c13k" and not r["swapped"]}
    uni = lambda i: "true" if i in same else "uniform"
    fit_u = [i for i in sorted(fit_ids) if all((i, "uniform", s) in pos for s in (False, True))]
    U = bf16_to_f32(acts[layer + 1][[pos[(i, "uniform", s)] for i in fit_u for s in (False, True)]])
    n_tok = np.repeat([toks[(i, uni(i))] for i in fit_u], 2).astype(float)
    L = ((U - U.mean(0)) * (n_tok - n_tok.mean())[:, None]).mean(0)
    L /= np.linalg.norm(L)
    d_perp = d - (d @ L) * L
    d_perp /= np.linalg.norm(d_perp)
    ids = [i for i in ids if all((i, c, s) in pos for c in ("ambiguous", "uniform") for s in (False, True))]
    gap = {}
    for i in ids:
        A = bf16_to_f32(acts[layer + 1][[pos[(i, "ambiguous", s)] for s in (False, True)]]) @ d_perp
        Uu = bf16_to_f32(acts[layer + 1][[pos[(i, "uniform", s)] for s in (False, True)]]) @ d_perp
        gap[i] = float((A - Uu).mean())
    tokdiff = {i: toks[(i, "ambiguous")] - toks[(i, uni(i))] for i in ids}
    return gap, tokdiff, round(float(d @ L), 4)


def h3c_a(out_dir, rows, records, ans, human, blind, layer):
    hum = {h["problem_id"]: h for h in human["problems"] if h["dataset"] == "c13k"}
    gap, tokdiff, cos_len = projection_gaps(out_dir, rows, records, sorted(blind), layer)
    ids = [i for i in sorted(gap) if i in hum and ("c13k", i, "ambiguous") in ans and ("c13k", i, "uniform") in ans]
    x = np.array([gap[i] for i in ids])
    y = np.array([hum[i]["residual"] for i in ids])
    k = np.array([hum[i]["n_outcomes_B"] for i in ids])
    t = np.array([tokdiff[i] for i in ids])
    beh = np.array([ans[("c13k", i, "ambiguous")] - ans[("c13k", i, "uniform")] for i in ids])
    rel = 1 - np.mean([hum[i]["se2"] for i in ids]) / y.var()
    primary = partial_spearman(x, y, [k, t])
    return {
        "layer": layer, "cos_direction_length": cos_len, "problems": len(ids),
        "primary_partial_spearman": primary,
        "supported": bool(primary["rho"] < 0 and primary["p_one_sided_negative"] < 0.05),
        "human_residual_reliability": round(float(rel), 3),
        "rho_noise_corrected": round(primary["rho"] / np.sqrt(rel), 4) if rel > 0 else None,
        "raw_spearman": partial_spearman(x, y, []),
        "behavioral_gap_instead": partial_spearman(beh, y, [k, t]),
        "projection_gap_controlling_behavior_too": partial_spearman(x, y, [k, t, beh]),
        "spearman_projection_gap_vs_behavioral_gap": round(float(stats.spearmanr(x, beh).statistic), 4),
    }


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--out", help="run directory (default outputs/<model>)")
    ap.add_argument("--no-activations", action="store_true", help="Amendment 1 only (no activation cache needed)")
    args = ap.parse_args()
    frozen = os.environ.get("PREREG_CHECKED") == "1" or subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "prereg-v2", "HEAD"]).returncode == 0
    assert frozen, "the amendments (tag prereg-v2) are not in this checkout's history; the 452 stay blind"

    out_dir = Path(args.out) if args.out else output_dir(args.model)
    rows = read_jsonl(STIMULI)
    blind = problem_sets(rows)["blind"]
    records = read_jsonl(out_dir / "records.jsonl")
    human = json.loads(HUMAN.read_text())
    ans = model_answers(records, rows)

    result = {"model": args.model, "confirmatory": args.model in ("qwen", "gemma"),
              "amendment1": amendment1(ans, rows, human, blind)}
    print(json.dumps({k: v.get("verdict", v) if isinstance(v, dict) else v for k, v in result["amendment1"].items()}, indent=2), flush=True)
    if not args.no_activations:
        layer = json.loads((out_dir / "causal.json").read_text())["selected_layer"]
        result["h3c_a"] = h3c_a(out_dir, rows, records, ans, human, blind, int(layer))
        print(json.dumps(result["h3c_a"]["primary_partial_spearman"]), flush=True)
    (out_dir / "human_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"written to {out_dir / 'human_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
