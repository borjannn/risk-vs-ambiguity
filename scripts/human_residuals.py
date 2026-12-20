"""Per-problem human ambiguity attitude beyond a uniform prior (pre-registration Amendments 1 and 2).

The same baseline as task 2 (scripts/power_analysis.py, unchanged): a gradient-boosted regressor
trained on the risky no-feedback problems predicts the human choice rate from the outcome
distributions. Applied to each ambiguous problem with B's probabilities set to a uniform prior
over B's listed outcomes (w = 1), it gives the rate a uniform-prior decision maker would have.

  residual = observed no-feedback rate of B (the ambiguous option) - that prediction
  (negative = aversion beyond the prior)

Human data only; no model output is read. The per-problem residuals are the human side of the
Amendment 1 comparison (their mean) and of H3C-A (the per-problem values). The means reproduce
task 2's "gap vs. a uniform prior": +1.1 pt (choices13k, 452) and -7.1 pt (CPC18, 40).

Writes results/human_residuals.json.
Usage: uv run scripts/human_residuals.py
"""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from gambles import load_c13k, load_cpc18
from power_analysis import ROOT, features, with_prior

OUT = ROOT / "results" / "human_residuals.json"
N_BOOT = 2000
rng = np.random.default_rng(0)


def residuals(df, dataset):
    """df: one row per problem with dist_A, dist_B, Corr, Amb, rate, rate_se2 (no-feedback)."""
    risky, amb = df[~df.Amb], df[df.Amb]
    X = np.array([features(r.dist_A, r.dist_B, r.Corr) for r in risky.itertuples()])
    fit = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=0).fit(X, risky.rate)
    pred = fit.predict(np.array([features(r.dist_A, with_prior(r.dist_B, 1.0), r.Corr) for r in amb.itertuples()]))
    ids = amb.Problem if dataset == "c13k" else amb.index
    rows = [{"dataset": dataset, "problem_id": int(pid), "rate_B": round(float(r.rate), 6),
             "pred_uniform": round(float(p), 6), "residual": round(float(r.rate - p), 6),
             "se2": round(float(r.rate_se2), 8), "n_outcomes_B": len(r.dist_B)}
            for pid, r, p in zip(ids, amb.itertuples(), pred)]
    res = np.array([r["residual"] for r in rows])
    boot = res[rng.integers(0, len(res), (N_BOOT, len(res)))].mean(1)
    summary = {"n": len(rows), "mean": round(float(res.mean()), 4),
               "ci95": [round(float(v), 4) for v in np.percentile(boot, [2.5, 97.5])],
               "sd": round(float(res.std(ddof=1)), 4),
               # Share of between-problem variance in the residual that is not sampling noise.
               "reliability": round(float(1 - np.mean([r["se2"] for r in rows]) / res.var()), 3)}
    return rows, summary


def main():
    c13k = load_c13k()
    nofb = c13k[~c13k.Feedback]
    c_rows, c_sum = residuals(nofb, "c13k")
    p_rows, p_sum = residuals(load_cpc18(), "cpc18")
    out = {"method": "task 2 baseline (power_analysis.py), w = 1; residual = rate_B - prediction; negative = aversion",
           "summary": {"c13k": c_sum, "cpc18": p_sum}, "problems": c_rows + p_rows}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=2))
    print(f"written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
