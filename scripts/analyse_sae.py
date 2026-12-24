"""Applies the rules of SAE_EXPERIMENT.md. CPU only.

Reads answers.jsonl, scores.jsonl and features.json from outputs/<model>/sae_<main|pilot>/ and
writes sae_results.json next to them. 95% intervals: bootstrap over problems, 2,000 resamples.
Usage: uv run scripts/analyse_sae.py --model qwen35base [--pilot] [--dir PATH]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyse_ambiguity import MIN_GAP, mean_ci
from analyse_mechanism import Answers, ratio, slope
from build_ambiguity_probes import PHRASINGS
from model_utils import MODELS, output_dir, read_jsonl


KEEP = 0.9  # share of the unedited model's P(A) + P(B) that an edit must leave (Qwen3.5 has only about .89 to begin with)


def analyse(rows, scores, info):
    a = Answers(rows)
    ids = a.ids("baseline", "unknown")
    p = {c: a.p("baseline", c, ids) for c in (*PHRASINGS, *{t for _, t in PHRASINGS.values()}, "true")}
    twin = {**{k: t for k, (_, t) in PHRASINGS.items()}, "true": "p50"}

    def restoration(run, cond="unknown"):
        return ratio(a.p(run, cond, ids) - p[cond], p[twin[cond]] - p[cond])

    runs = [r for r in dict.fromkeys(r["run"] for r in rows) if r not in ("baseline", "rebuilt")]
    out = {"n": len(ids), "layer": info["layer"], "gaps": {k: mean_ci(p[k] - p[twin[k]]) for k in PHRASINGS},
           "restoration": {r: restoration(r) for r in runs}}
    out["matched_mean"] = round(float(np.mean([out["restoration"][r]["value"] for r in runs if r.startswith("matched")])), 4)

    mass = lambda run, c: round(a.mass(run, c, ids) / a.mass("baseline", c, ids), 4)
    answers = lambda run, *conds: all(mass(run, c) >= KEEP for c in conds)
    out["mass"] = {"baseline": round(a.mass("baseline", "unknown", ids), 4), "kept": {r: mass(r, "unknown") for r in (*runs, "rebuilt")}}

    unk, p50 = a.p("rebuilt", "unknown", ids), a.p("rebuilt", "p50", ids)
    kept, shift = ratio(p50 - unk, p["p50"] - p["unknown"]), mean_ci(p50 - p["p50"])
    ok = bool(out["gaps"]["unknown"]["ci95"][1] < 0 and kept["value"] >= 0.8 and abs(shift["mean"]) <= 0.05
              and answers("rebuilt", "unknown", "p50"))
    out["E0"] = {"gap_kept": kept, "twin_shift": shift, "variance_explained": info["variance_explained"], "valid": ok}
    rule = lambda x: bool(x) if ok else None

    ten = out["restoration"]["top10"]
    best = max(out["restoration"][r]["ci95"][1] for r in runs if r.startswith("matched"))
    out["E1"] = {"top10": ten, "highest_matched_ci": best, "supported": rule(ten["ci95"][0] > max(1 / 3, best) and answers("top10", "unknown"))}

    other = {}
    for k in PHRASINGS:
        if k != "unknown":
            weak = abs(out["gaps"][k]["mean"]) < MIN_GAP
            r = {n: restoration(n, k) for n in ("top10", "direction", "full")}
            other[k] = {**r, "gap_too_small": weak, "mass_kept": mass("top10", k),
                        "passes": bool(not weak and r["top10"]["value"] >= ten["value"] / 2 and answers("top10", k))}
    # Half of nothing is nothing: without an effect for `unknown` there is nothing to generalise.
    out["E2"] = {"phrasings": other, "supported": rule(ten["ci95"][0] > 0 and answers("top10", "unknown") and sum(v["passes"] for v in other.values()) >= 4)}

    move = {c: slope(p["p50"] - p[c], a.p("top10", c, ids) - p[c]) for c in ("unknown", "true")}
    out["E3"] = {"transfer": move, "mass_kept": {c: mass("top10", c) for c in move},
                 "supported": rule(move["unknown"]["ci95"][0] > 0 and move["true"]["value"] <= move["unknown"]["value"] / 2
                                   and answers("top10", *move))}

    mean = {c: float(np.mean([s["score"] for s in scores if s["condition"] == c])) for c in dict.fromkeys(s["condition"] for s in scores)}
    share = abs(mean["about"] / mean["unknown"]) if mean["unknown"] else None
    out["E4"] = {"change_of_the_ten": {c: round(v, 4) for c, v in mean.items()}, "about_over_unknown": share and round(share, 4),
                 "supported": rule(share is not None and share <= 0.5)}
    out["verdicts"] = {k: out[k].get("supported", out[k].get("valid")) for k in ("E0", "E1", "E2", "E3", "E4")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--dir")
    args = ap.parse_args()
    d = Path(args.dir) if args.dir else output_dir(args.model) / f"sae_{'pilot' if args.pilot else 'main'}"
    info = json.loads((d / "features.json").read_text(encoding="utf-8"))
    res = {"model": args.model, "pilot": args.pilot, **analyse(read_jsonl(d / "answers.jsonl"), read_jsonl(d / "scores.jsonl"), info)}
    (d / "sae_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["verdicts"], indent=2), f"-> {d / 'sae_results.json'}")


if __name__ == "__main__":
    main()
