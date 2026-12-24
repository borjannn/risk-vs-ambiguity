"""Applies the rules of MECHANISM_EXPERIMENTS.md to whichever parts have finished. CPU only.

Reads patch.jsonl, subspace.jsonl and thinking.jsonl from outputs/<model>/mechanism_<main|pilot>/
and writes mechanism_results.json next to them. 95% intervals: bootstrap over problems, 2,000 resamples.
Usage: uv run scripts/analyse_mechanism.py --model qwen [--pilot] [--dir PATH] [--layer L]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from analyse_ambiguity import average_orders, boot, interval, mean_ci
from build_mechanism_probes import OUT as PROBES
from model_utils import MODELS, ROOT, output_dir, read_jsonl

GROUPS = ("before", "prob", "b_rest", "other", "question", "template", "last")
MAP_PROBLEMS = 150
EQUAL = r"equal(ly)?[ -](likely|probab|chance|odds|weight)|50 ?[/-] ?50|50 ?%|0\.5\b|uniform|1/2\b|principle of indifference"
WORST = r"worst|pessimis|maximin|minimax|could be (as high as 100|100|0)|downside"
MIN_MASS = 0.9    # job 2's capability check: mean P(A) + P(B) under an edit
MIN_STATED, MIN_AGREE = 0.5, 0.95
AVOID = r"ambiguity[- ]avers|unknown (risk|probabilit\w+)[^.]{0,60}(risk|avoid|uncertain|worse|prefer)|uncertain\w*[^.]{0,40}(avoid|risk)|safer|avoid(ing)? (the )?(unknown|uncertain|ambigu)"


class Answers:
    def __init__(self, rows):
        self.data = average_orders(rows)

    def ids(self, run, cond):
        return sorted(k[2] for k in self.data if k[0] == run and k[3] == cond)

    def p(self, run, cond, ids):
        return np.array([self.data[(run, "mech", i, cond)]["p"] for i in ids])

    def mass(self, run, cond, ids):
        return float(np.mean([self.data[(run, "mech", i, cond)]["mass"] for i in ids]))


# How a trace states its choice. Case matters for the letter ("a" is a word), not for the words.
STATED = (r"(?i:go(?:ing)? with|choose|pick|select|recommend|prefer|favou?r|lean(?:ing)? towards?)\s+(?i:option\s+)?\**([AB])\b",
          r"(?i:answer|choice|decision)\b[^.\n]{0,60}?(?:\b(?i:is|be)\b|:)\s*(?i:clearly\s+|therefore\s+)?\**(?i:option\s+)?\**([AB])\b",
          r"\b([AB])\**\s+(?i:is|seems|looks|wins|appears)\b[^.\n]{0,40}?(?i:better|best|rational|stronger|preferable|clear)\b",
          r"(?m:^)\s*\**(?i:option\s+)?([AB])\**\.?\s*$")


def stated_choice(trace):
    """The option a trace settles on: the last such statement in its final 300 characters, or None."""
    found = [(m.start(1), m.group(1)) for pattern in STATED for m in re.finditer(pattern, trace.strip()[-300:])]
    return max(found)[1] if found else None


def ratio(shift, gap):
    """Mean shift over mean gap, with a bootstrap over problems."""
    idx = boot(len(gap))
    return {"value": round(float(shift.mean() / gap.mean()), 4), "ci95": interval(shift[idx].mean(1) / gap[idx].mean(1)), "n": len(gap)}


def slope(x, y):
    idx = boot(len(x))
    return {"value": round(float(x @ y / (x @ x)), 4), "ci95": interval((x[idx] * y[idx]).sum(1) / (x[idx] ** 2).sum(1)), "n": len(x)}


# ---------------------------------------------------------------- P

def patching(rows, layer, ranks):
    a = Answers(rows)
    runs = list(dict.fromkeys(r["run"] for r in rows))

    def restoration(run, base="unknown", source="p50"):
        ids = a.ids(run, base)
        if run.startswith("map|"):
            ids = [i for i in ids if ranks[i] < MAP_PROBLEMS]
        x = a.p("baseline", base, ids)
        return ratio(a.p(run, base, ids) - x, a.p("baseline", source, ids) - x)

    ids = a.ids("baseline", "unknown")
    out = {"gap": mean_ci(a.p("baseline", "unknown", ids) - a.p("baseline", "p50", ids)), "layer": layer, "map": {}, "components": {}, "bundles": {}}
    for run in runs:
        kind, *rest = run.split("|")
        if kind == "map":
            out["map"].setdefault(rest[0], {})[int(rest[1])] = restoration(run)
        elif kind == "component":
            out["components"][f"{rest[0]} {rest[1]}"] = restoration(run)
        elif kind == "bundle":
            out["bundles"][rest[0]] = restoration(run)
    out["share"] = {name: {part: restoration(f"share|{name}|{part}", *pair) for part in ("full", "along", "rest", "random")}
                    for name, pair in (("into_unknown", ("unknown", "p50")), ("into_p50", ("p50", "unknown")))}
    out["top_components"] = sorted(out["components"], key=lambda k: -out["components"][k]["value"])[:5]
    worst = max(abs(v["value"]) for v in out["map"]["before"].values())
    ok = worst <= 0.02
    out["P0"] = {"largest_effect_before_the_difference": worst, "valid": ok}
    last, share = out["map"]["last"], out["share"]["into_unknown"]
    early = last.get(layer - 4)
    out["P1"] = {"four_layers_before": early, "at_layer": last[layer],
                 "supported": bool(early["value"] <= 0.25 and last[layer]["value"] >= 0.5) if ok and early else None}
    out["P2"] = {"supported": bool(share["along"]["value"] >= share["full"]["value"] / 2 and share["along"]["value"] > share["rest"]["value"]) if ok else None}
    return out


# ---------------------------------------------------------------- S

def subspaces(rows, choice, ev_diff):
    a = Answers([r for r in rows if r["split"] == "test"])
    ids = a.ids("baseline", "unknown")
    base = {c: a.p("baseline", c, ids) for c in ("unknown", "p50", "true")}
    better = np.array([ev_diff[i] > 0 for i in ids])
    share = lambda p: float(((p > 0.5) == better).mean())
    out = {"gap": mean_ci(base["unknown"] - base["p50"]), "chosen": choice["best"], "n": len(ids),
           "probability_words_on_select_only": max((v, k) for k, v in choice["S1"].items() if "|prob|" in k)}
    for run in ("S1", "S2", "S3_mean"):
        c = ratio(a.p(run, "unknown", ids) - base["unknown"], base["p50"] - base["unknown"])
        twin = mean_ci(a.p(run, "p50", ids) - base["p50"])
        ev = [round(share(base["true"]), 4), round(share(a.p(run, "true", ids)), 4)]
        mass = {k: round(a.mass(run, k, ids), 4) for k in ("unknown", "p50", "true")}
        out[run] = {"closure": c, "twin_shift": twin, "higher_ev_share": ev, "mass": mass,
                    "supported": bool(c["ci95"][0] > 1 / 3 and abs(twin["mean"]) <= 0.05 and ev[0] - ev[1] <= 0.10
                                      and min(mass.values()) >= MIN_MASS)}
    del out["S3_mean"]["supported"]  # reported beside S3, no rule of its own
    move = lambda run, c: slope(base["p50"] - base[c], a.p(f"{run}|{c}", c, ids) - base[c])
    s = {f"{run}|{c}": move(run, c) for run in ("S3", "S3_random") for c in ("unknown", "true")}
    amb, rnd, stated = s["S3|unknown"], s["S3_random|unknown"], s["S3|true"]
    mass = {k: round(a.mass(k, k.split("|")[1], ids), 4) for k in s}
    out["S3"] = {"transfer": s, "mass": mass,
                 "supported": bool(amb["ci95"][0] > max(1 / 3, rnd["ci95"][1]) and stated["value"] <= amb["value"] / 2
                                   and min(mass["S3|unknown"], mass["S3|true"]) >= MIN_MASS)}
    return out


# ---------------------------------------------------------------- T

def thinking(rows, ev_diff):
    a = Answers(rows)
    on = [r for r in rows if r["run"] == "on"]
    # A resubmitted job may still be under way: use the problems that are complete.
    ids = sorted(set.intersection(*(set(a.ids(run, c)) for run in ("off", "on") for c in ("unknown", "p50", "true"))))
    gap = {run: a.p(run, "unknown", ids) - a.p(run, "p50", ids) for run in ("off", "on")}
    better = np.array([ev_diff[i] > 0 for i in ids])
    right = {run: ((a.p(run, "true", ids) > 0.5) == better).astype(float) for run in ("off", "on")}
    truncated = float(np.mean([r["truncated"] for r in on]))
    change, g_on, ev = mean_ci(gap["on"] - gap["off"]), mean_ci(gap["on"]), mean_ci(right["on"] - right["off"])
    # The answer is read after "Answer:", where a model that has been thinking may put other words
    # first. So the option read must be the one its own text settles on.
    whole_traces = [(r, stated_choice(r["trace"])) for r in on if r["thought"] and not r["truncated"]]
    stated = [(r, c) for r, c in whole_traces if c]
    found = len(stated) / len(whole_traces) if whole_traces else 0.0
    agree = float(np.mean([c == ("B" if r["lp_b"] > r["lp_a"] else "A") for r, c in stated])) if stated else 0.0
    mass = {run: round(float(np.mean([a.mass(run, c, ids) for c in ("unknown", "p50", "true")])), 4) for run in ("off", "on")}
    ok = truncated <= 0.20 and found >= MIN_STATED and agree >= MIN_AGREE
    traces = [r["trace"] for r in on if r["condition"] == "unknown" and r["thought"]]
    says = lambda pattern: round(float(np.mean([bool(re.search(pattern, t, re.I)) for t in traces])), 4) if traces else None
    whole = [i for i in ids if not any(r["truncated"] for r in on if r["problem_id"] == i)]
    out = {"n": len(ids), "gap_off": mean_ci(gap["off"]), "gap_on": g_on, "higher_ev_share": {k: round(float(v.mean()), 4) for k, v in right.items()},
           "tokens_median": float(np.median([r["n_tokens"] for r in on])), "did_not_think": round(float(np.mean([not r["thought"] for r in on])), 4),
           "gap_on_without_truncated": mean_ci(a.p("on", "unknown", whole) - a.p("on", "p50", whole)) if whole else None,
           "traces": {"n": len(traces), "assume_equal_odds": says(EQUAL), "worst_case": says(WORST), "unknown_as_reason": says(AVOID)},
           "T0": {"truncated": round(truncated, 4), "choice_stated": round(found, 4), "stated_equals_read": round(agree, 4), "mass": mass, "valid": ok},
           "T1": {"change_in_gap": change, "supported": bool(change["ci95"][0] > 0) if ok else None},
           "T2": {"supported": bool(-0.03 < g_on["ci95"][0] and g_on["ci95"][1] < 0.03) if ok else None},
           "T3": {"change_in_higher_ev_share": ev, "supported": bool(ev["ci95"][0] > 0) if ok else None}}
    return out


def verdicts(res):
    return {k: v[k].get("supported", v[k].get("valid")) for v in (res.get("P", {}), res.get("S", {}), res.get("T", {}))
            for k in ("P0", "P1", "P2", "S1", "S2", "S3", "T0", "T1", "T2", "T3") if k in v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--dir")
    ap.add_argument("--layer", type=int, help="smoke tests only")
    args = ap.parse_args()
    d = Path(args.dir) if args.dir else output_dir(args.model) / f"mechanism_{'pilot' if args.pilot else 'main'}"
    layer = args.layer if args.layer is not None else int(json.loads((ROOT / "results" / "local" / args.model / "causal.json").read_text())["selected_layer"])
    probes = read_jsonl(PROBES)
    ranks, ev_diff = {s["problem_id"]: s["rank"] for s in probes}, {s["problem_id"]: s["ev_diff_true"] for s in probes}
    res = {"model": args.model, "pilot": args.pilot}
    if (d / "patch.jsonl").exists():
        res["P"] = patching(read_jsonl(d / "patch.jsonl"), layer, ranks)
    if (d / "subspace.jsonl").exists():
        res["S"] = subspaces(read_jsonl(d / "subspace.jsonl"), json.loads((d / "subspace_choice.json").read_text()), ev_diff)
    if (d / "thinking_done.json").exists():
        res["T"] = thinking(read_jsonl(d / "thinking.jsonl"), ev_diff)
    res["verdicts"] = verdicts(res)
    (d / "mechanism_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["verdicts"], indent=2), f"-> {d / 'mechanism_results.json'}")


if __name__ == "__main__":
    main()
