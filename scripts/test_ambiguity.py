"""Checks for the ambiguity experiments (AMBIGUITY_EXPERIMENTS.md). No GPU and no downloads.

  probes    blinding, split and prompt-format checks on the built file
  recovery  simulated models with a known answer: the analysis must find it, and find nothing in a
            simulated uniform-prior model, a model that reacts only to the word "unknown", and a
            model whose known-urn answers are off
  tiny      scripts/ambiguity_run.py end to end on a random 4-layer model made on the spot

Usage: uv run --group ml scripts/test_ambiguity.py [probes] [recovery] [tiny]
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from analyse_ambiguity import analyse, crossing, verdicts
from build_ambiguity_probes import EVENTS, MATCH_P, OUT, PHRASINGS, WIDTHS, content_key
from model_utils import ROOT, STIMULI, problem_sets, read_jsonl, user_message


def test_probes():
    stim, probes = read_jsonl(STIMULI), read_jsonl(OUT)
    sets = problem_sets(stim)
    real = [r for r in probes if r["test"] != "matching"]
    ids = {s: {r["problem_id"] for r in real if r["split"] == s} for s in ("dev", "fit", "confirm")}
    used = set().union(*ids.values())
    assert not used & sets["all"] and not used & sets["blind"], "an already used or blind problem got in"
    assert sum(map(len, ids.values())) == len(used) == 1100, "splits overlap"
    old = {content_key(r) for r in stim if r["dataset"] == "c13k" and r["condition"] == "true" and r["source_amb"]}
    new = {content_key(r) for r in stim if r["dataset"] == "c13k" and r["condition"] == "true" and r["problem_id"] in used}
    assert not old & new, "a prompt equals one of the 2,513"
    old_prompts = {r["prompt"] for r in stim if r["dataset"] == "c13k" and r["source_amb"]}
    assert not old_prompts & {r["prompt"] for r in real if r["condition"] == "unknown"}
    # Same text as the main runs for the two shared conditions.
    main = {(r["problem_id"], r["condition"]): r["prompt"] for r in stim if r["dataset"] == "c13k"}
    for r in real:
        if r["test"] == "wording" and r["condition"] in ("unknown", "p50"):
            assert r["prompt"] == main[(r["problem_id"], {"unknown": "ambiguous", "p50": "uniform"}[r["condition"]])]
        assert "{" not in r["prompt"]
    for r in probes:
        assert user_message(r["prompt"], True) != user_message(r["prompt"]) or r["test"] == "sides"
    print(f"probes ok: {len(probes)} prompts, {len(used)} new problems, none among the {len(sets['all'])} used ones")


def simulate(probes, phrase_gap, colour_gap, width_effect, m_unknown, m_known, shared=True, side_effect=0.0, seed=0):
    """Rows as ambiguity_run.py writes them, for a model whose logits we choose. Label bias +2 for B."""
    rng = np.random.default_rng(seed)
    base_level = {}

    def logit(r):
        c = r["condition"]
        if r["test"] == "matching":
            if r["option"] == "gamble_unknown":
                m = m_unknown["single"]
            else:
                urn, e = r["option"].rsplit("_", 1)
                m = (m_unknown if urn == "urn_unknown" else m_known)["single" if len(e) == 1 else "pair"]
            return 8 * (m - r["p"] / 100) + rng.normal(0, 0.05)
        x = base_level.setdefault(r["problem_id"], rng.normal(0, 1)) + rng.normal(0, 0.05)
        if r["test"] == "wording":
            return x - phrase_gap.get(c, 0) - (colour_gap if c == "colour_unknown" else 0)
        if r["test"] == "graded":
            return x - width_effect * r["width"] / 100
        return x + side_effect * (c.startswith("A_unknown") - c.endswith("B_unknown"))

    def rows(run, stims, change=lambda r: 0.0):
        for r in stims:
            x = logit(r) + change(r)
            proj = {"projection": phrase_gap.get(r["condition"], 0) + width_effect * r.get("width", 0) / 100 + rng.normal(0, 0.05)}
            for swapped in (False, True):
                y = (-x if swapped else x) + 2  # log-odds of label B
                yield {**{k: r[k] for k in ("test", "problem_id", "condition")}, "run": run, "swapped": swapped,
                       "lp_a": -np.log1p(np.exp(y)), "lp_b": -np.log1p(np.exp(-y)), **proj}

    test = [r for r in probes if r["split"] == "confirm"]
    base = list(rows("baseline", test))
    sub, abl = [r for r in test if r["rank"] < 300], []
    for k, (_, twin) in PHRASINGS.items():
        stims = [r for r in sub if r["test"] == "wording" and r["condition"] in (k, twin)]
        for label, share in {"own": 0.6, "others": 0.5 if shared else 0.05, "colour": 0, "random0": 0, "random1": 0, "random2": 0}.items():
            abl += rows(f"{k}|{label}", stims, lambda r: share * phrase_gap.get(r["condition"], 0))
    abl += rows("graded|own", [r for r in sub if r["test"] == "graded"], lambda r: 0.6 * width_effect * r["width"] / 100)
    return base, abl


def test_recovery():
    probes = read_jsonl(OUT)
    known = {"single": 1 / 3, "pair": 2 / 3}
    everywhere = {k: 1.0 for k in PHRASINGS}

    res = analyse(*simulate(probes, everywhere, 0.0, 1.0, {"single": 0.20, "pair": 0.50}, known, side_effect=1.0))
    assert all(verdicts(res).values()), verdicts(res)
    # b = 1 - .2 - .5 = .3 and a = 3 (1/3 - .3) = .1 by construction.
    assert abs(res["M"]["M1"]["unknown_minus_known"]["mean"] - 0.30) < 0.02, res["M"]["M1"]
    assert abs(res["M"]["M2"]["unknown_minus_known"]["mean"] - 0.10) < 0.02, res["M"]["M2"]
    assert abs(res["W"]["transfer"]["some"]["own"]["closure"] - 0.6) < 0.05, "closure not recovered"
    print("recovery ok: ambiguity-averse model, all rules pass and a, b and closure are recovered")

    v = verdicts(analyse(*simulate(probes, {}, 0.0, 0.0, known, known)))
    assert v.pop("M0") and not v.pop("W2") and not any(v.values()), v
    print("recovery ok: uniform-prior model, no effect claimed")

    v = verdicts(analyse(*simulate(probes, {"unknown": 1.0}, 0.8, 0.0, known, known, shared=False)))
    assert not any(v[k] for k in ("W1", "W2", "W4", "M1", "M2", "G1", "G2")), v
    print("recovery ok: model that only dislikes the word, W1, W2, W4 and G fail")

    v = verdicts(analyse(*simulate(probes, everywhere, 0.0, 1.0, {"single": 0.2, "pair": 0.5}, {"single": 0.2, "pair": 0.5})))
    assert v["M0"] is False and v["M1"] is None and v["M2"] is None, v
    print("recovery ok: miscalibrated known urn, M is not interpreted")

    p = np.array(MATCH_P) / 100
    assert crossing(-np.ones(len(p)))[1] and crossing(np.ones(len(p)))[1]
    assert abs(crossing(3 * (0.42 - p))[0] - 0.42) < 1e-6


def make_tiny(path):
    """A random 4-layer Llama with a tokenizer trained on our own prompts."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.train_from_iterator([r["prompt"] for r in read_jsonl(OUT)[:2000]], trainers.BpeTrainer(
        vocab_size=600, special_tokens=["<s>", "</s>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>")
    tok.chat_template = "{% for m in messages %}<s>{{ m['role'] }}\n{{ m['content'] }}</s>{% endfor %}"
    tok.save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=1024)).save_pretrained(path)


# Runs ambiguity_run.main with a plain loader: model_utils.load_model needs `accelerate`, which the
# laptop may lack. The real loader is the one jobs 1-4 use.
DRIVER = """
import sys, torch, ambiguity_run as ar
from transformers import AutoModelForCausalLM, AutoTokenizer
def load(path, spec=None):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    return AutoTokenizer.from_pretrained(path), model, {"n_layers": model.config.num_hidden_layers}
ar.load_model = load
sys.argv[0] = "ambiguity_run.py"
ar.main()
"""


def test_tiny():
    with tempfile.TemporaryDirectory() as tmp:
        model, out = Path(tmp) / "model", Path(tmp) / "out"
        make_tiny(model)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}
        env.pop("PREREG_CHECKED", None)
        run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, env=env)
        cmd = ["-c", DRIVER, "--model", "qwen", "--model-path", str(model), "--layer", "2", "--limit", "6", "--out", str(out)]
        refused = run(*cmd)
        tagged = subprocess.run(["git", "rev-parse", "-q", "--verify", "ambiguity-v1"], cwd=ROOT, capture_output=True).returncode == 0
        assert tagged or (refused.returncode and "not fixed yet" in refused.stderr), "ran on confirm without the tag"
        done = run(*cmd, "--allow-untagged")
        assert done.returncode == 0, done.stderr[-3000:]
        with np.load(out / "directions.npz") as z:
            dirs = {k: z[k] for k in z.files if k.startswith("dir_")}
        assert len(dirs) == 2 * len(PHRASINGS) + 1 + 3 and all(abs(np.linalg.norm(d) - 1) < 1e-4 for d in dirs.values())
        base, abl = read_jsonl(out / "baseline.jsonl"), read_jsonl(out / "ablate.jsonl")
        want = [r for r in read_jsonl(OUT) if r["split"] == "confirm" and r["rank"] < 6]
        assert len(base) == 2 * len(want) and all(np.isfinite(r["projection"]) for r in base)
        assert len(abl) == 2 * 6 * (len(PHRASINGS) * 2 * 6 + len(WIDTHS)), len(abl)
        b = {(r["stim_id"], r["swapped"]): r["lp_b"] for r in base}
        moved = np.mean([abs(r["lp_b"] - b[(r["stim_id"], r["swapped"])]) for r in abl if r["run"] == "unknown|own"])
        assert moved > 0, "the ablation hook changed nothing"
        ana = run("scripts/analyse_ambiguity.py", "--model", "qwen", "--dir", str(out))
        assert ana.returncode == 0, ana.stderr[-3000:]
        assert set(json.loads((out / "results.json").read_text())["verdicts"]) == {"W1", "W2", "W3", "W4", "M0", "M1", "M2", "G1", "G2"}
        again = run(*cmd, "--allow-untagged")
        assert again.returncode == 0 and "baseline done" not in again.stdout, "a finished stage was rerun"
        print(f"tiny ok: refused without the tag, {len(base)} baseline and {len(abl)} ablation answers, analysis and resume work")


if __name__ == "__main__":
    tests = {"probes": test_probes, "recovery": test_recovery, "tiny": test_tiny}
    for name in sys.argv[1:] or tests:
        tests[name]()
