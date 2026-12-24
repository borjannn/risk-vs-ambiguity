"""Prompts for the sparse-autoencoder experiment. Design: SAE_EXPERIMENT.md.

Continues the problem list where build_mechanism_probes.py stops, so it shares no problem with the
other experiments (except the pilot's, which are their dev problems), the 2,513 ambiguous ones or
the 452 blind ones.

Writes data/processed/sae_probes.jsonl (gitignored) and results/sae_probes_summary.json with its
SHA-256. Usage: uv run scripts/build_sae_probes.py [--check]
"""

import argparse
import hashlib
import json

import build_mechanism_probes as mech
from build_ambiguity_probes import PHRASINGS, SIZES, TWINS, eligible
from build_stimuli import PROMPT, describe, fmt_outcome
from model_utils import ROOT, STIMULI, read_jsonl

OUT = ROOT / "data" / "processed" / "sae_probes.jsonl"
SUMMARY = ROOT / "results" / "sae_probes_summary.json"
SPLITS = {"sae_fit": 300, "sae_select": 100, "sae_test": 300}
ABOUT = "{h} with probability about 50%, {l} with probability about 50%"


def build(rows):
    problems, _ = eligible(rows)
    usable = lambda ps: [r for r in ps if not r["uniform_equals_true"]]
    parts = {"dev": usable(problems[: SIZES["dev"]])[: mech.N_DEV]}
    rest, start = usable(problems[sum(SIZES.values()):]), sum(mech.SPLITS.values())
    for name, n in SPLITS.items():
        parts[name] = rest[start:start + n]
        assert len(parts[name]) == n, "not enough problems"
        start += n
    out = []
    for split, ps in parts.items():
        for rank, r in enumerate(ps):
            dist_b = {o: p for o, p in r["B_true"]}
            fill = dict(zip("hl", map(fmt_outcome, sorted(dist_b, reverse=True))))
            texts = {"unknown": PHRASINGS["unknown"][0], "p50": TWINS["p50"]}
            if split in ("dev", "sae_test"):
                texts |= {**{k: t for k, (t, _) in PHRASINGS.items()}, **TWINS, "about": ABOUT}
            texts = {k: t.format(**fill) for k, t in texts.items()}
            if split in ("dev", "sae_test"):
                texts["true"] = describe(dist_b)
            for cond, b in texts.items():
                out.append({"stim_id": f"sae-{r['problem_id']}-{cond}", "split": split, "rank": rank, "problem_id": r["problem_id"],
                            "condition": cond, "prompt": PROMPT.format(A=describe({o: p for o, p in r["A"]}), B=b)})
    assert len({r["stim_id"] for r in out}) == len(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the build differs from the committed summary")
    args = ap.parse_args()
    out = build(read_jsonl(STIMULI))
    data = "".join(json.dumps(r) + "\n" for r in out).encode()
    summary = {"sha256": hashlib.sha256(data).hexdigest(), "prompts": len(out), "problems": {"dev": mech.N_DEV, **SPLITS}}
    if args.check:
        assert summary["sha256"] == json.loads(SUMMARY.read_text())["sha256"], "prompts differ from the committed ones"
    else:
        SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    OUT.write_bytes(data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
