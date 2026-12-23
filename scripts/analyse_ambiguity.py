"""Applies the rules of AMBIGUITY_EXPERIMENTS.md to one model's answers. CPU only.

Reads baseline.jsonl and ablate.jsonl from outputs/<model>/ambiguity_<split>/ (scripts/ambiguity_run.py)
and writes results.json next to them. Intervals are percentile bootstraps over problems (or over
prize pairs for matching), 2,000 resamples.
Usage: uv run scripts/analyse_ambiguity.py --model qwen [--split dev] [--dir PATH]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

from build_ambiguity_probes import EVENTS, MATCH_P, PHRASINGS, WIDTHS
from model_utils import MODELS, output_dir, read_jsonl

N_BOOT = 2000
MIN_GAP = 0.03      # W4: a smaller gap has no meaningful closure
CENSOR_MAX = 0.20   # M0
CALIBRATION = 0.05  # M0


def boot(n):
    return np.random.default_rng(0).integers(0, n, (N_BOOT, n))


def interval(samples):
    return [round(float(v), 4) for v in np.percentile(samples, [2.5, 97.5])]


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    return {"mean": round(float(x.mean()), 4), "ci95": interval(x[boot(len(x))].mean(1)), "n": len(x)}


def average_orders(rows):
    """(run, test, problem, condition) -> P, logit and projection of the original Option B, A+B mass."""
    acc = {}
    for r in rows:
        x = r["lp_a"] - r["lp_b"] if r["swapped"] else r["lp_b"] - r["lp_a"]
        acc.setdefault((r["run"], r["test"], r["problem_id"], r["condition"]), {})[r["swapped"]] = (
            1 / (1 + np.exp(-x)), x, r.get("projection", np.nan), np.exp(r["lp_a"]) + np.exp(r["lp_b"]))
    assert all(len(v) == 2 for v in acc.values()), "a prompt is missing one of its two orders"
    return {k: dict(zip(("p", "logit", "projection", "mass"), np.mean(list(v.values()), axis=0))) for k, v in acc.items()}


def column(data, run, test, cond, ids, field="p"):
    return np.array([data[(run, test, i, cond)][field] for i in ids])


def problems(data, run, test, cond):
    return sorted(k[2] for k in data if k[0] == run and k[1] == test and k[3] == cond)


# ---------------------------------------------------------------- W

def wording(base, abl):
    ids = problems(base, "baseline", "wording", "unknown")
    col = lambda c, f="p": column(base, "baseline", "wording", c, ids, f)
    out = {"gaps": {}, "transfer": {}}
    for k, (_, twin) in PHRASINGS.items():
        out["gaps"][k] = {**mean_ci(col(k) - col(twin)), "logit": mean_ci(col(k, "logit") - col(twin, "logit")),
                          "mass": round(float(col(k, "mass").mean()), 4)}
    main = out["gaps"]["unknown"]["mean"]
    below = sum(g["ci95"][1] < 0 for g in out["gaps"].values())
    median = float(np.median([g["mean"] for g in out["gaps"].values()]))
    out["W1"] = {"phrasings_below_0": below, "median_gap": round(median, 4), "supported": bool(below >= 5 and main < 0 and median <= main / 2)}

    colour = mean_ci(col("colour_unknown") - col("colour_blue"))
    bound = abs(main) / 4
    out["W2"] = {"irrelevant_gap": colour, "bound": round(bound, 4),
                 "supported": bool(main < 0 and -bound < colour["ci95"][0] and colour["ci95"][1] < bound)}

    sides = problems(base, "baseline", "sides", "A_p50_B_p50")
    if sides:
        s = lambda a, b: column(base, "baseline", "sides", f"A_{a}_B_{b}", sides)
        ref = s("p50", "p50")
        a_only = mean_ci(s("unknown", "p50") - ref)
        out["W3"] = {"A_unknown": a_only, "B_unknown": mean_ci(s("p50", "unknown") - ref), "both_unknown": mean_ci(s("unknown", "unknown") - ref),
                     "supported": a_only["ci95"][0] > 0}

    passes = 0
    for k, (_, twin) in PHRASINGS.items():
        sub = problems(abl, f"{k}|own", "wording", k)
        amb, uni = (column(base, "baseline", "wording", c, sub) for c in (k, twin))
        gap, idx = uni - amb, boot(len(sub))
        res = {"gap": round(float(gap.mean()), 4)}
        for label in ("own", "others", "colour", "random0", "random1", "random2"):
            shift = column(abl, f"{k}|{label}", "wording", k, sub) - amb
            res[label] = {"shift": mean_ci(shift), "twin_shift": mean_ci(column(abl, f"{k}|{label}", "wording", twin, sub) - uni)}
            if gap.mean() >= MIN_GAP:
                res[label]["closure"] = round(float(shift.mean() / gap.mean()), 4)
                res[label]["closure_ci95"] = interval(shift[idx].mean(1) / gap[idx].mean(1))
        ok = False
        if gap.mean() >= MIN_GAP:
            noise = max(res[f"random{i}"]["closure_ci95"][1] for i in range(3))
            ok = res["own"]["closure"] > 0 and res["others"]["closure"] >= res["own"]["closure"] / 2 and res["others"]["closure_ci95"][0] > noise
        res["passes"] = bool(ok)
        passes += ok
        out["transfer"][k] = res
    out["W4"] = {"phrasings_passing": int(passes), "supported": bool(passes >= 5)}
    return out


# ---------------------------------------------------------------- M

def crossing(logits):
    """p at which the choice flips from the urn (logit > 0) to the stated gamble, after a
    monotone fit. Returns (matching probability, was it outside the tested range?)."""
    p = np.array(MATCH_P) / 100
    y = IsotonicRegression(increasing=False).fit_transform(p, logits)
    if y[0] <= 0:
        return p[0] / 2, True
    if y[-1] > 0:
        return (1 + p[-1]) / 2, True
    i = int(np.flatnonzero(y > 0)[-1])
    return float(p[i] + (p[i + 1] - p[i]) * y[i] / (y[i] - y[i + 1])), False


def matching(base):
    pairs = problems(base, "baseline", "matching", f"gamble_unknown_p{MATCH_P[0]}")
    m, censored, broken = {}, {}, {}
    for opt in [f"{u}_{e}" for u in ("urn_unknown", "urn_known") for e in EVENTS] + ["gamble_unknown"]:
        curves = np.array([[base[("baseline", "matching", i, f"{opt}_p{p}")]["logit"] for p in MATCH_P] for i in pairs])
        res = [crossing(c) for c in curves]
        m[opt], censored[opt] = np.array([r[0] for r in res]), np.array([r[1] for r in res])
        broken[opt] = float((np.diff(curves, axis=1) > 0).mean())
    out, index = {}, {}
    for u in ("urn_unknown", "urn_known"):
        single = np.mean([m[f"{u}_{e}"] for e in EVENTS if len(e) == 1], axis=0)
        double = np.mean([m[f"{u}_{e}"] for e in EVENTS if len(e) == 2], axis=0)
        index[u] = {"b": 1 - single - double, "a": 3 * (1 / 3 - (double - single))}
        out[u] = {"single": mean_ci(single), "pair": mean_ci(double), "aversion_b": mean_ci(index[u]["b"]), "insensitivity_a": mean_ci(index[u]["a"]),
                  "outside_range": round(float(np.mean([censored[f"{u}_{e}"].mean() for e in EVENTS])), 4),
                  "non_monotonic_steps": round(float(np.mean([broken[f"{u}_{e}"] for e in EVENTS])), 4)}
    out["gamble_unknown"] = {**mean_ci(m["gamble_unknown"]), "outside_range": round(float(censored["gamble_unknown"].mean()), 4)}
    k = out["urn_known"]
    valid = abs(k["single"]["mean"] - 1 / 3) <= CALIBRATION and abs(k["pair"]["mean"] - 2 / 3) <= CALIBRATION and k["outside_range"] <= CENSOR_MAX
    out["M0"] = {"valid": bool(valid)}
    for name, key in (("M1", "b"), ("M2", "a")):
        d = mean_ci(index["urn_unknown"][key] - index["urn_known"][key])
        out[name] = {"unknown_minus_known": d, "supported": bool(d["ci95"][0] > 0) if valid else None}
    return out


# ---------------------------------------------------------------- G

def slopes(y, widths):
    w = np.array(widths, dtype=float) / 100
    return (y - y.mean(1, keepdims=True)) @ (w - w.mean()) / ((w - w.mean()) ** 2).sum()


def trend(y, widths, sign):
    rho = float(spearmanr(widths, y.mean(0)).statistic)
    s = mean_ci(slopes(y, widths))
    edge = s["ci95"][0] if sign > 0 else -s["ci95"][1]
    return {"by_width": {int(w): round(float(v), 4) for w, v in zip(widths, y.mean(0))}, "spearman": round(rho, 4),
            "slope_per_100_points": s, "supported": bool(sign * rho >= 0.9 and edge > 0)}


def graded(base, abl):
    ids = problems(base, "baseline", "graded", "width2")
    grab = lambda data, run, f, sel: np.array([column(data, run, "graded", f"width{w}", sel, f) for w in WIDTHS]).T
    proj, p = grab(base, "baseline", "projection", ids), grab(base, "baseline", "p", ids)
    out = {"G1": trend(proj, WIDTHS, +1), "G2": trend(p, WIDTHS, -1),
           "G1_without_width100": trend(proj[:, :-1], WIDTHS[:-1], +1), "G2_without_width100": trend(p[:, :-1], WIDTHS[:-1], -1)}
    ref = {f: {c: column(base, "baseline", "wording", c, ids, f).mean() for c in ("unknown", "p50")} for f in ("projection", "p")}
    # 0 = like a stated 50%, 1 = like "unknown".
    out["width100_relative_to_unknown"] = {
        f: round(float((y[:, -1].mean() - ref[f]["p50"]) / (ref[f]["unknown"] - ref[f]["p50"])), 4) for f, y in (("projection", proj), ("p", p))}
    sub = problems(abl, "graded|own", "graded", "width2")
    before, after = slopes(grab(base, "baseline", "p", sub), WIDTHS), slopes(grab(abl, "graded|own", "p", sub), WIDTHS)
    out["p_slope_under_ablation"] = {"before": mean_ci(before), "after": mean_ci(after), "change": mean_ci(after - before)}
    return out


def analyse(base_rows, abl_rows):
    base, abl = average_orders(base_rows), average_orders(abl_rows)
    return {"W": wording(base, abl), "M": matching(base), "G": graded(base, abl),
            "mean_mass": round(float(np.mean([v["mass"] for v in base.values()])), 4)}


def verdicts(res):
    w, m, g = res["W"], res["M"], res["G"]
    out = {k: w[k]["supported"] for k in ("W1", "W2", "W3", "W4") if k in w}
    return {**out, "M0": m["M0"]["valid"], "M1": m["M1"]["supported"], "M2": m["M2"]["supported"],
            "G1": g["G1"]["supported"], "G2": g["G2"]["supported"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--split", default="confirm", choices=("dev", "confirm"))
    ap.add_argument("--dir")
    args = ap.parse_args()
    d = Path(args.dir) if args.dir else output_dir(args.model) / f"ambiguity_{args.split}"
    res = {"model": args.model, "split": args.split, "meta": json.loads((d / "meta.json").read_text()),
           **analyse(read_jsonl(d / "baseline.jsonl"), read_jsonl(d / "ablate.jsonl"))}
    res["verdicts"] = verdicts(res)
    (d / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["verdicts"], indent=2))
    print(f"mean A+B mass {res['mean_mass']} -> {d / 'results.json'}")


if __name__ == "__main__":
    main()
