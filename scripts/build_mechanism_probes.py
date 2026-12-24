"""Prompts for the patching (P), subspace (S) and thinking (T) tests. Design: MECHANISM_EXPERIMENTS.md.

Continues the problem list of build_ambiguity_probes.py where that experiment stops, so the two
share no problem (except the pilot's, which are its dev problems) and neither touches the 2,513
ambiguous ones or the 452 blind ones.

Writes data/processed/mechanism_probes.jsonl (gitignored) and results/mechanism_probes_summary.json
with its SHA-256. Usage: uv run scripts/build_mechanism_probes.py [--check]
"""

import argparse
import hashlib
import json

from build_ambiguity_probes import PHRASINGS, SIZES, TWINS, eligible
from build_stimuli import PROMPT, describe, fmt_outcome
from model_utils import ROOT, STIMULI, read_jsonl

OUT = ROOT / "data" / "processed" / "mechanism_probes.jsonl"
SUMMARY = ROOT / "results" / "mechanism_probes_summary.json"
SPLITS = {"patch": 300, "sub_fit": 800, "sub_select": 100, "sub_test": 400, "think": 200}
N_DEV = 40


def build(rows):
    problems, _ = eligible(rows)
    usable = lambda ps: [r for r in ps if not r["uniform_equals_true"]]
    parts = {"dev": usable(problems[: SIZES["dev"]])[:N_DEV]}
    rest, start = usable(problems[sum(SIZES.values()):]), 0
    for name, n in SPLITS.items():
        parts[name] = rest[start:start + n]
        assert len(parts[name]) == n, "not enough problems"
        start += n
    out = []
    for split, ps in parts.items():
        for rank, r in enumerate(ps):
            dist_b = {o: p for o, p in r["B_true"]}
            fill = dict(zip("hl", map(fmt_outcome, sorted(dist_b, reverse=True))))
            for cond, b in (("unknown", PHRASINGS["unknown"][0].format(**fill)), ("p50", TWINS["p50"].format(**fill)), ("true", describe(dist_b))):
                out.append({"stim_id": f"mech-{r['problem_id']}-{cond}", "split": split, "rank": rank, "problem_id": r["problem_id"],
                            "condition": cond, "ev_diff_true": r["ev_B_true"] - r["ev_A"],
                            "prompt": PROMPT.format(A=describe({o: p for o, p in r["A"]}), B=b)})
    assert len({r["stim_id"] for r in out}) == len(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the build differs from the committed summary")
    args = ap.parse_args()
    out = build(read_jsonl(STIMULI))
    data = "".join(json.dumps(r) + "\n" for r in out).encode()
    summary = {"sha256": hashlib.sha256(data).hexdigest(), "prompts": len(out), "problems": {"dev": N_DEV, **SPLITS}}
    if args.check:
        assert summary["sha256"] == json.loads(SUMMARY.read_text())["sha256"], "prompts differ from the committed ones"
    else:
        SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    OUT.write_bytes(data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
