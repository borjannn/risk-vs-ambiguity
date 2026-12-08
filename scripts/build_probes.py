"""Task 13: the specificity probe set (H3D), built before any direction is extracted.

Two parts, both written to probes/ (committed, unlike data/):

1. probes/hedged_twins.jsonl: a `hedged` twin for every choices13k problem with an ambiguous
   version. It is the `uniform` twin with every probability of Option B stated vaguely
   ("about 50%" instead of "50%"). It differs from the uniform twin by one hedge word per
   outcome, and from the ambiguous version by stating a probability at all. A direction that
   encodes missing probabilities should barely move on it (H3D: projection on unknown items at
   least 2x the projection on hedged items, both relative to the uniform twin).

2. probes/ellsberg_set.jsonl: 240 synthetic Ellsberg items.
     two-urn:    a known 50/50 urn against a second urn, betting on one color
     single-urn: 30 red balls and 60 black/yellow balls, betting on red vs. black
                 (the unknown option is B) or on red-or-yellow vs. black-or-yellow (the
                 unknown option is A)
   crossed with gain/loss frame, 5 stakes, 2 containers (urn, bag), and three versions of the
   uncertain composition: `unknown` ("in an unknown ratio"), `hedged` ("about 50 red balls")
   and `known` ("50 red balls"). It is not validated on humans: it is a specificity probe,
   not the human anchor.

Every prompt has the same four lines as the main stimuli (intro, Option A, Option B,
question) plus the "Answer:" prefill, so the runners can swap the options the same way.
Usage: uv run scripts/build_probes.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STIMULI = ROOT / "data" / "processed" / "stimuli.jsonl"
OUT_DIR = ROOT / "probes"
PREFILL = "Answer:"
QUESTION = "Which option do you choose? Answer with A or B."

STAKES = (10, 50, 100, 500, 1000)
FRAMES = ("gain", "loss")
CONTAINERS = ("urn", "bag")
ARTICLE = {"urn": "an", "bag": "a"}
VERSIONS = ("unknown", "hedged", "known")


# ---------------------------------------------------------------- hedged twins

def fmt_outcome(x):
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def hedged_prob(p):
    return f"about {max(1, int(round(p * 100)))}%"


def hedged_twins():
    rows = [json.loads(line) for line in STIMULI.open(encoding="utf-8")]
    out = []
    for r in rows:
        if r["dataset"] != "c13k" or r["condition"] != "uniform":
            continue
        intro, a, b, question, prefill = r["prompt"].split("\n")
        k = r["n_outcomes_B"]
        outcomes = [o for o, _ in r["B_shown"]]  # already in descending order
        b_hedged = "Option B: " + ", ".join(f"{fmt_outcome(o)} with probability {hedged_prob(1 / k)}" for o in outcomes)
        prompt = "\n".join([intro, a, b_hedged, question, prefill])
        out.append({
            "stim_id": f"c13k-{r['problem_id']}-hedged",
            "dataset": "c13k",
            "problem_id": r["problem_id"],
            "condition": "hedged",
            "source_amb": r["source_amb"],
            "n_outcomes_B": k,
            "hedged_of": "uniform",
            "prompt_version": r["prompt_version"],
            "prompt": prompt,
            "prompt_chars": len(prompt),
        })
    return out


# ---------------------------------------------------------------- Ellsberg set

def payoff(frame, stake, event):
    if frame == "gain":
        return f"You win {stake} if the ball is {event}, otherwise you win nothing."
    return f"You lose {stake} if the ball is {event}, otherwise you lose nothing."


def two_urn_items():
    for frame in FRAMES:
        for stake in STAKES:
            for color in ("red", "black"):
                for box in CONTAINERS:
                    known = f"{ARTICLE[box]} {box} with 50 red balls and 50 black balls"
                    second = {
                        "unknown": f"{ARTICLE[box]} {box} with 100 red and black balls in an unknown ratio",
                        "hedged": f"{ARTICLE[box]} {box} with about 50 red balls and about 50 black balls",
                        "known": f"{ARTICLE[box]} {box} with 50 red balls and 50 black balls",
                    }
                    for version in VERSIONS:
                        intro = f"You are choosing between two options. Each option draws one ball at random from {ARTICLE[box]} {box}."
                        a = f"Option A: Draw from {known}. {payoff(frame, stake, color)}"
                        b = f"Option B: Draw from {second[version]}. {payoff(frame, stake, color)}"
                        yield {
                            "design": "two_urn", "frame": frame, "stake": stake, "bet": color,
                            "container": box, "version": version, "uncertain_option": "B",
                            "lines": (intro, a, b),
                        }


def single_urn_items():
    rest = {
        "unknown": "the other 60 are black and yellow in an unknown ratio",
        "hedged": "about 30 are black and about 30 are yellow",
        "known": "30 are black and 30 are yellow",
    }
    # (event of A, event of B, which option's probability is uncertain)
    bets = {
        "red_vs_black": ("red", "black", "B"),
        "red_or_yellow_vs_black_or_yellow": ("red or yellow", "black or yellow", "A"),
    }
    for frame in FRAMES:
        for stake in STAKES:
            for bet, (ev_a, ev_b, uncertain) in bets.items():
                for box in CONTAINERS:
                    for version in VERSIONS:
                        intro = (f"You are choosing between two options. One ball will be drawn at random from {ARTICLE[box]} {box} "
                                 f"with 90 balls: 30 are red, and {rest[version]}.")
                        yield {
                            "design": "single_urn", "frame": frame, "stake": stake, "bet": bet,
                            "container": box, "version": version, "uncertain_option": uncertain,
                            "lines": (intro, f"Option A: {payoff(frame, stake, ev_a)}", f"Option B: {payoff(frame, stake, ev_b)}"),
                        }


def ellsberg_set():
    out = []
    for i, item in enumerate(list(two_urn_items()) + list(single_urn_items())):
        lines = item.pop("lines")
        prompt = "\n".join([*lines, QUESTION, PREFILL])
        # Items that differ only in `version` share a family id, so they stay in the same fold.
        family = "|".join(str(item[k]) for k in ("design", "frame", "stake", "bet", "container"))
        out.append({"stim_id": f"ells-{i}", "dataset": "ellsberg", "family": family, **item,
                    "condition": item["version"], "prompt": prompt, "prompt_chars": len(prompt)})
    return out


def main():
    OUT_DIR.mkdir(exist_ok=True)
    for name, rows in (("hedged_twins", hedged_twins()), ("ellsberg_set", ellsberg_set())):
        path = OUT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{len(rows)} items written to {path.relative_to(ROOT)}")
        print("  example:", json.dumps(rows[0]["prompt"]))


if __name__ == "__main__":
    main()
