"""Exploratory activation analyses (tasks 20, 22, 28), from job 1's cache. CPU only.

Designs in EXPLORATORY_DESIGNS.md. Analysis set only: the pilot and the 452 blind
human-comparison problems are dropped by ID when the row table is built (build_rows).

--part distance  (task 22) at every residual state, two-outcome problems, orders averaged, token-length direction removed:
    - distance of the ambiguous, hedged and true versions from the uniform twin (stated p = 0.5):
      length of the mean paired difference, bias-corrected, in units of the uniform twins' spread;
      true versions are binned by stated probability. Sign-flip permutation p within problem
      (BH over states), bootstrap CIs over problems.
    - probability subspace: paired differences true - uniform regressed on (p - .5) and
      (p - .5)^2, on training folds. Held out: AUC of ambiguous vs uniform along the linear
      axis (margin: 0.4-0.6), with the true twins at other stated
      probabilities as positive control, the stated probability whose predicted position is nearest to the
      ambiguous centroid, and the share of the ambiguous shift that lies inside the subspace.
--part frames    (task 28) cross-fitted projection gap per problem at job 2's layer, by frame.
--part align     (task 20) behavior-aligned directions, fitted on job 2's fit split:
    Lasso (penalty by 5-fold CV) of each problem's logit gap on its activation difference
    (ambiguous - uniform), per candidate layer; ridge as a check. Cosine with diff-of-means,
    a half-split ceiling for both methods and an unrelated direction (option order) as floor.
    Directions go to extra_dirs.npz for scripts/causal_extra.py.

Writes outputs/<model>/extras_<part>.json.
Usage: uv run --group ml scripts/activation_extras.py --model qwen --part distance
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import Lasso, LassoCV, RidgeCV
from sklearn.metrics import roc_auc_score

from analyse_activations import build_rows, logit_tested
from causal import split
from loss_framing import frame
from model_utils import MODELS, STIMULI, bf16_to_f32, open_acts, output_dir, problem_sets, read_jsonl

N_FOLDS, N_BOOT, N_PERM = 5, 1000, 1000
BINS = {"p<.25": (0, .25), ".25-.45": (.25, .45), ".55-.75": (.55, .75), "p>.75": (.75, 1.01)}
P_GRID = np.linspace(0.01, 0.99, 99)
JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def cos(a, b):
    return round(float(unit(a) @ unit(b)), 4)


def length_direction(U, tok):
    """How the uniform prompts' activations vary with their own token count (as in analyse_activations)."""
    return unit(((U - U.mean(0)) * (tok - tok.mean())[:, None]).mean(0))


class Data:
    """Order-averaged activations of the analysis set, one residual state at a time."""

    def __init__(self, out_dir):
        self.rows = read_jsonl(STIMULI)
        self.sets = problem_sets(self.rows)
        self.records = read_jsonl(out_dir / "records.jsonl")
        self.acts, index = open_acts(out_dir)
        self.ids, self.pos, self.p_high = build_rows(index, self.rows, self.sets)
        assert set(self.ids) <= self.sets["analysis"] and not set(self.ids) & (self.sets["blind"] | self.sets["pilot"])
        self.same = {r["problem_id"] for r in self.rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
        keep = set(self.ids)
        uni = lambda i: "true" if i in self.same else "uniform"
        lg, tok = {}, {}
        for r in self.records:
            if r["dataset"] == "c13k" and r["problem_id"] in keep:
                lg.setdefault((r["problem_id"], r["condition"]), []).append(logit_tested(r))
                tok[(r["problem_id"], r["condition"])] = r["prompt_tokens"]
        self.logit_gap = {i: float(np.mean(lg[(i, "ambiguous")]) - np.mean(lg[(i, uni(i))])) for i in self.ids}
        self.base_logit = {i: float(np.mean(lg[(i, uni(i))])) for i in self.ids}
        self.tokens = {i: float(tok[(i, uni(i))]) for i in self.ids}

    def get(self, state, ids, cond, swapped=None):
        sides = (False, True) if swapped is None else (swapped,)
        return np.mean([bf16_to_f32(self.acts[state][[self.pos[(i, cond, s)] for i in ids]]) for s in sides], axis=0)


# ---------------------------------------------------------------- task 22

def distance_stats(D, scale, rng, test=False):
    """Bias-corrected length of the mean of the rows of D, in units of `scale`, via the Gram matrix."""
    n = len(D)
    G = (D @ D.T).astype(np.float64)
    diag = np.diag(G).copy()
    unbiased = lambda total, own: (total - own) / (n * (n - 1))  # estimates the squared norm of the true mean
    root = lambda v: np.sqrt(np.maximum(v, 0)) / scale
    out = {"n": n, "distance": round(float(root(unbiased(G.sum(), diag.sum()))), 4)}
    W = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(np.float64)
    # Resampled problems repeat, so a pair of copies of one problem is not an independent pair: drop them all.
    total, own = np.einsum("bi,bi->b", W @ G, W), (W**2) @ diag
    pairs = n**2 - (W**2).sum(1)
    out["ci95"] = [round(float(v), 4) for v in np.percentile(root((total - own) / pairs), [2.5, 97.5])]
    if test:
        S = rng.choice([-1.0, 1.0], size=(N_PERM, n))
        null = np.einsum("bi,bi->b", S @ G, S)
        out["p_sign_flip"] = round(float((1 + (null >= G.sum()).sum()) / (1 + N_PERM)), 5)
    return out


def distance_state(data, state, ids, folds):
    rng = np.random.default_rng(state)
    p = np.array([data.p_high[i] for i in ids])
    tok = np.array([data.tokens[i] for i in ids])
    U, A, H, T = (data.get(state, ids, c) for c in ("uniform", "ambiguous", "hedged", "true"))
    if np.abs(A - U).max() == 0:
        return {"state": state, "identical": True}  # state 0: the last token is the same everywhere
    L = length_direction(U, tok)
    U, A, H, T = (X - (X @ L)[:, None] * L for X in (U, A, H, T))
    scale = float(np.sqrt(((U - U.mean(0)) ** 2).sum(1).mean()))
    res = {"state": state, "uniform_spread": round(scale, 4),
           "ambiguous": distance_stats(A - U, scale, rng, test=True), "hedged": distance_stats(H - U, scale, rng, test=True),
           "true_by_stated_p": {b: distance_stats((T - U)[k], scale, rng) for b, (lo, hi) in BINS.items()
                                if (k := (p >= lo) & (p < hi)).sum() >= 10}}
    axis_a, axis_u, axis_t, axis_T, pos_a, pos_h = (np.empty(len(ids)) for _ in range(6))
    nearest, nearest_h, inside = [], [], []
    z = np.column_stack([p - .5, (p - .5) ** 2])
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        B = np.linalg.lstsq(z[tr], (T - U)[tr], rcond=None)[0]  # [2, d], no intercept: zero shift at p = .5
        b = unit(B[0])
        # Positions are paired shifts from the uniform twin, scaled so 1 unit = 1 unit of stated probability.
        per_p = np.linalg.norm(B[0])
        axis_a[te], axis_u[te], axis_T[te] = A[te] @ b, U[te] @ b, T[te] @ b
        axis_t[te], pos_a[te], pos_h[te] = ((X - U)[te] @ b / per_p for X in (T, A, H))
        Q = np.linalg.qr(B.T)[0]
        curve = np.column_stack([P_GRID - .5, (P_GRID - .5) ** 2]) @ B @ Q
        near = lambda v: float(P_GRID[((curve - v @ Q) ** 2).sum(1).argmin()])
        m = (A - U)[te].mean(0)
        nearest.append(near(m))
        nearest_h.append(near((H - U)[te].mean(0)))
        inside.append(float(((m @ Q) ** 2).sum() / (m @ m)))
    auc = roc_auc_score(np.r_[np.ones(len(ids)), np.zeros(len(ids))], np.r_[axis_a, axis_u])
    idx = rng.integers(0, len(ids), (300, len(ids)))
    y = np.r_[np.ones(len(ids)), np.zeros(len(ids))]
    boots = [roc_auc_score(y, np.r_[axis_a[j], axis_u[j]]) for j in idx]
    mean_ci = lambda v: [round(float(v.mean()), 4), *(round(float(q), 4) for q in np.percentile(v[idx].mean(1), [2.5, 97.5]))]
    # Positive control: the same AUC for true twins at other stated probabilities. If these stay near
    # 0.5 too, the axis cannot detect a different probability and the ambiguous AUC means nothing.
    control = {name: round(float(roc_auc_score(np.r_[np.ones(k.sum()), np.zeros(k.sum())], np.r_[axis_T[k], axis_u[k]])), 4)
               for name, (lo, hi) in BINS.items() if (k := (p >= lo) & (p < hi)).sum() >= 10}
    res["probability_subspace"] = {
        "auc_true_vs_uniform_by_stated_p": control,
        "position_ambiguous_minus_uniform_p_units": mean_ci(pos_a), "position_hedged_minus_uniform_p_units": mean_ci(pos_h),
        "nearest_stated_p_hedged_by_fold": [round(v, 2) for v in nearest_h],
        "r_true_shift_vs_p": round(float(np.corrcoef(axis_t, p)[0, 1]), 4),  # is the axis valid at all?
        "auc_ambiguous_vs_uniform": round(float(auc), 4), "auc_ci95": [round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])],
        "nearest_stated_p_by_fold": [round(v, 2) for v in nearest], "share_of_ambiguous_shift_inside": round(float(np.mean(inside)), 4)}
    return res


def part_distance(data, out_dir, states):
    ids = [i for i in data.ids if i in data.p_high]
    folds = np.random.default_rng(0).permutation(len(ids)) % N_FOLDS
    states = states or range(data.acts.shape[0])
    res = Parallel(n_jobs=JOBS, verbose=5)(delayed(distance_state)(data, s, ids, folds) for s in states)
    tested = [r for r in res if "ambiguous" in r]
    for c in ("ambiguous", "hedged"):
        for r, q in zip(tested, stats.false_discovery_control([r[c]["p_sign_flip"] for r in tested])):
            r[c]["p_bh"] = round(float(q), 5)
    return {"problems": len(ids), "auc_margin": [0.4, 0.6], "per_state": res}


# ---------------------------------------------------------------- task 28

def part_frames(data, out_dir, layer):
    ids, stim = data.ids, {r["stim_id"]: r for r in data.rows}
    A, U = data.get(layer + 1, ids, "ambiguous"), data.get(layer + 1, ids, "uniform")
    folds = np.random.default_rng(0).permutation(len(ids)) % N_FOLDS
    gap = np.empty(len(ids))
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        gap[te] = (A - U)[te] @ unit((A - U)[tr].mean(0))
    fr = np.array([frame([o for o, _ in stim[f"c13k-{i}-true"]["B_true"]]) for i in ids])
    lg = np.array([data.logit_gap[i] for i in ids])
    rng, out = np.random.default_rng(0), {}
    for f in ("gain", "mixed", "loss"):
        g, b = gap[fr == f], lg[fr == f]
        boots = g[rng.integers(0, len(g), (2000, len(g)))].mean(1)
        out[f] = {"n": len(g), "projection_gap": round(float(g.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])],
                  "spearman_with_logit_gap": round(float(stats.spearmanr(g, b).statistic), 4)}
    return {"layer": layer, "by_frame": out}


# ---------------------------------------------------------------- task 20

def fit_layer(data, layer, fit):
    X = data.get(layer + 1, fit, "ambiguous") - data.get(layer + 1, fit, "uniform")
    y = np.array([data.logit_gap[i] for i in fit])
    dom = unit(X.mean(0))
    s = X.std()  # one global scale, so the penalty path is comparable across layers
    Z = (X - X.mean(0)) / s
    cv = LassoCV(alphas=30, eps=1e-2, cv=5, max_iter=5000).fit(Z, y)
    r2 = float(1 - cv.mse_path_.mean(1).min() / y.var())
    ridge = RidgeCV(alphas=np.logspace(1, 7, 13)).fit(Z, y)
    # The gap partly tracks how attractive the option was to begin with: refit with that regressed out.
    b = np.array([data.base_logit[i] for i in fit])
    y_res = y - np.polyval(np.polyfit(b, y, 1), b)
    lasso_res = LassoCV(alphas=30, eps=1e-2, cv=5, max_iter=5000).fit(Z, y_res)
    half = np.random.default_rng(layer).permutation(len(fit)) % 2 == 0
    h = [Lasso(alpha=cv.alpha_, max_iter=5000).fit(Z[k], y[k]).coef_ for k in (half, ~half)]
    order = data.get(layer + 1, fit, "uniform", True).mean(0) - data.get(layer + 1, fit, "uniform", False).mean(0)
    # Nested subspace for the rank sweep: diff-of-means first, then the main axes of what it leaves over.
    R = X - (X @ dom)[:, None] * dom
    V = np.linalg.svd(R, full_matrices=False)[2][:4]
    lasso = cv.coef_
    info = {"layer": layer, "lasso_cv_r2": round(r2, 4), "lasso_alpha": float(cv.alpha_), "lasso_nonzero": int((lasso != 0).sum()),
            "cos_lasso_dom": cos(lasso, dom), "cos_ridge_dom": cos(ridge.coef_, dom), "cos_lasso_ridge": cos(lasso, ridge.coef_),
            "corr_gap_with_baseline": round(float(np.corrcoef(b, y)[0, 1]), 4),
            "cos_lasso_baseline_removed_vs_lasso": cos(lasso_res.coef_, lasso), "cos_lasso_baseline_removed_vs_dom": cos(lasso_res.coef_, dom),
            "ceiling_lasso_half_split": cos(*h), "ceiling_dom_half_split": cos(X[half].mean(0), X[~half].mean(0)),
            "floor_dom_vs_option_order": cos(dom, order), "floor_lasso_vs_option_order": cos(lasso, order)}
    # Oriented towards ambiguity: positive = more ambiguous. A higher logit gap means LESS avoidance.
    d = unit(lasso) if (lasso != 0).any() else np.zeros_like(dom)
    d = d if X.mean(0) @ d >= 0 else -d
    info["aligned_projection_gap"] = round(float(X.mean(0) @ d), 4)
    return info, d.astype(np.float32), np.vstack([dom, V]).astype(np.float32)


def part_align(data, out_dir, layers):
    fit = sorted(split(data.sets["analysis"])["fit"] & set(data.ids))
    res = Parallel(n_jobs=JOBS, verbose=5)(delayed(fit_layer)(data, l, fit) for l in layers)
    np.savez(out_dir / "extra_dirs.npz", layers=np.array(layers), aligned=np.stack([r[1] for r in res]), subspace=np.stack([r[2] for r in res]))
    return {"fit_problems": len(fit), "per_layer": [r[0] for r in res]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--part", required=True, choices=("distance", "frames", "align"))
    ap.add_argument("--out", help="run directory (default outputs/<model>)")
    ap.add_argument("--states", type=int, nargs="*", help="distance: only these residual states (smoke tests)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else output_dir(args.model)
    data = Data(out_dir)
    causal = json.loads((out_dir / "causal.json").read_text())
    if args.part == "distance":
        res = part_distance(data, out_dir, args.states)
    elif args.part == "frames":
        res = part_frames(data, out_dir, int(causal["selected_layer"]))
    else:
        res = part_align(data, out_dir, [int(l) for l in causal["candidate_layers"]])
    path = out_dir / f"extras_{args.part}.json"
    path.write_text(json.dumps({"model": args.model, "exploratory": True, **res}, indent=2) + "\n")
    print(f"written to {path}", flush=True)


if __name__ == "__main__":
    main()
