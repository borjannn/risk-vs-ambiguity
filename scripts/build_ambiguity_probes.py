"""Prompts for the wording (W), matching (M) and graded (G) tests. Design: AMBIGUITY_EXPERIMENTS.md.

Uses only choices13k problems that participants saw with stated probabilities, which the main runs
never used. The 2,513 ambiguous problems (and so the 452 blind ones) are excluded by ID and by
content: a problem is dropped if its ambiguous prompt equals that of any of them.

Writes data/processed/ambiguity_probes.jsonl (gitignored; the build is deterministic) and
results/ambiguity_probes_summary.json with its SHA-256. --check compares with the committed hash.
Usage: uv run scripts/build_ambiguity_probes.py [--check]
"""

import argparse
import hashlib
import json

import numpy as np

from build_stimuli import PROMPT, describe, fmt_outcome
from model_utils import ROOT, STIMULI, read_jsonl

OUT = ROOT / "data" / "processed" / "ambiguity_probes.jsonl"
SUMMARY = ROOT / "results" / "ambiguity_probes_summary.json"
SEED = 5
SIZES = {"dev": 100, "fit": 400, "confirm": 600}
N_PAIRS = {"dev": 10, "confirm": 100}  # prize pairs for the matching test

# phrasing -> (ambiguous text, twin name); twin name -> text. {h} and {l} are B's outcomes.
PHRASINGS = {
    "unknown": ("{h} with probability unknown, {l} with probability unknown", "p50"),
    "undisclosed": ("{h} with probability not disclosed, {l} with probability not disclosed", "p50"),
    "question": ("{h} with probability ?, {l} with probability ?", "p50"),
    "outcomes": ("{h} or {l}", "outcomes_p50"),
    "chances": ("{h} or {l}, with chances that are not given", "chances_p50"),
    "some": ("{h} with some probability, otherwise {l}", "some_p50"),
}
TWINS = {
    "p50": "{h} with probability 50%, {l} with probability 50%",
    "outcomes_p50": "{h} or {l}, each with probability 50%",
    "chances_p50": "{h} or {l}, with chances of 50% each",
    "some_p50": "{h} with probability 50%, otherwise {l}",
}
COLOUR = {"colour_unknown": TWINS["p50"] + ", ticket colour unknown", "colour_blue": TWINS["p50"] + ", ticket colour blue"}
WIDTHS = (2, 10, 20, 40, 60, 80, 100)
MATCH_P = (2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98)
EVENTS = {"r": "red", "b": "black", "y": "yellow", "rb": "red or black", "ry": "red or yellow", "by": "black or yellow"}
URNS = {
    "urn_unknown": "the urn holds 99 balls, red, black and yellow in an unknown mix",
    "urn_known": "the urn holds 99 balls, 33 red, 33 black and 33 yellow",
}


def band(w):
    lo, hi = 50 - w // 2, 50 + w // 2
    return f"{{h}} with probability between {lo}% and {hi}%, {{l}} with probability between {lo}% and {hi}%"


def content_key(row):
    """Everything the ambiguous prompt shows: Option A in full and B's outcomes."""
    return json.dumps([[[round(o, 6), round(p, 6)] for o, p in row["A"]], sorted(round(o, 6) for o, _ in row["B_true"])])


def eligible(rows):
    """Usable problems in a fixed random order. The first sum(SIZES) are used here, later ones by
    build_mechanism_probes.py."""
    true = [r for r in rows if r["dataset"] == "c13k" and r["condition"] == "true"]
    used = {content_key(r) for r in true if r["source_amb"]}
    counts, keep = {"stated_probability_problems": 0, "two_outcomes_and_ev_between": 0, "dropped_same_prompt_as_used": 0,
                    "dropped_duplicates": 0}, []
    seen = set()
    for r in sorted((r for r in true if not r["source_amb"]), key=lambda r: r["problem_id"]):
        counts["stated_probability_problems"] += 1
        out = [o for o, _ in r["B_true"]]
        if len(out) != 2 or not min(out) < r["ev_A"] < max(out):
            continue
        counts["two_outcomes_and_ev_between"] += 1
        key = content_key(r)
        if key in used:
            counts["dropped_same_prompt_as_used"] += 1
        elif key in seen:
            counts["dropped_duplicates"] += 1
        else:
            seen.add(key)
            keep.append(r)
    counts["available"] = len(keep)
    return [keep[i] for i in np.random.default_rng(SEED).permutation(len(keep))], counts


def choose_problems(rows):
    keep, counts = eligible(rows)
    parts, start = {}, 0
    for name, n in SIZES.items():
        assert start + n <= len(keep), "not enough problems"
        parts[name] = keep[start:start + n]
        start += n
    return parts, counts


def build(rows):
    parts, counts = choose_problems(rows)
    out = []

    def add(split, test, pid, cond, a, b, **extra):
        out.append({"stim_id": f"amb-{split}-{test}-{pid}-{cond}", "dataset": "ambiguity", "split": split, "test": test,
                    "problem_id": pid, "condition": cond, **extra, "prompt": PROMPT.format(A=a, B=b)})

    for split, problems in parts.items():
        for rank, r in enumerate(problems):
            pid = r["problem_id"]
            out_b = sorted((o for o, _ in r["B_true"]), reverse=True)
            fill = {"h": fmt_outcome(out_b[0]), "l": fmt_outcome(out_b[1])}
            a = describe({o: p for o, p in r["A"]})
            texts = {**{k: t for k, (t, _) in PHRASINGS.items()}, **TWINS, **COLOUR}
            for cond, t in texts.items():
                add(split, "wording", pid, cond, a, t.format(**fill), rank=rank)
            if split == "fit":
                continue
            for w in WIDTHS:
                add(split, "graded", pid, f"width{w}", a, band(w).format(**fill), rank=rank, width=w)
            if len(r["A"]) == 2:
                out_a = sorted((o for o, _ in r["A"]), reverse=True)
                fill_a = {"h": fmt_outcome(out_a[0]), "l": fmt_outcome(out_a[1])}
                for ca in ("p50", "unknown"):
                    for cb in ("p50", "unknown"):
                        ta, tb = (TWINS["p50"] if c == "p50" else PHRASINGS["unknown"][0] for c in (ca, cb))
                        add(split, "sides", pid, f"A_{ca}_B_{cb}", ta.format(**fill_a), tb.format(**fill), rank=rank)
        if split in N_PAIRS:
            pairs = list(dict.fromkeys(tuple(sorted((o for o, _ in r["B_true"]), reverse=True)) for r in problems))[: N_PAIRS[split]]
            assert len(pairs) == N_PAIRS[split]
            for i, (h, l) in enumerate(pairs):
                h, l = fmt_outcome(h), fmt_outcome(l)
                options = {f"{urn}_{e}": f"{h} if a ball drawn from an urn is {name}, otherwise {l}; {text}"
                           for urn, text in URNS.items() for e, name in EVENTS.items()}
                options["gamble_unknown"] = PHRASINGS["unknown"][0].format(h=h, l=l)
                for cond, b in options.items():
                    for p in MATCH_P:
                        add(split, "matching", i, f"{cond}_p{p}", f"{h} with probability {p}%, {l} with probability {100 - p}%", b,
                            option=cond, p=p, rank=i)
    assert len({r["stim_id"] for r in out}) == len(out)
    return out, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the build differs from the committed summary")
    args = ap.parse_args()
    out, counts = build(read_jsonl(STIMULI))
    data = "".join(json.dumps(r) + "\n" for r in out).encode()
    summary = {"sha256": hashlib.sha256(data).hexdigest(), "seed": SEED, "prompts": len(out), "selection": counts, "split": SIZES,
               "prompts_by_split_and_test": {}}
    for r in out:
        k = f"{r['split']}/{r['test']}"
        summary["prompts_by_split_and_test"][k] = summary["prompts_by_split_and_test"].get(k, 0) + 1
    if args.check:
        want = json.loads(SUMMARY.read_text())["sha256"]
        assert summary["sha256"] == want, f"prompts differ from the committed ones: {summary['sha256']} vs {want}"
    else:
        SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    OUT.write_bytes(data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
