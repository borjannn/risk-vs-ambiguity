"""Checks for the mechanism experiments (MECHANISM_EXPERIMENTS.md). No GPU needed.

  probes    blinding, splits, and no overlap with the ambiguity experiments
  recovery  simulated answers with a known truth, including the cases that must be rejected
  hooks     identities that hold for any model: patching text before the first difference does
            nothing, patching the last token after the last layer copies the answer, the direction's
            part and the rest add up, and the learned subspace lowers its loss
  tiny      the three scripts end to end on a small random model. By default a Llama made on the
            spot; `tiny=PATH` uses another one, e.g. the real architectures shrunk by
            scripts/make_tiny_model.py

Usage: uv run --group ml scripts/test_mechanism.py [probes] [recovery] [hooks] [tiny | tiny=PATH]
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from analyse_mechanism import patching, stated_choice, subspaces, thinking
from build_ambiguity_probes import OUT as AMBIGUITY
from build_ambiguity_probes import content_key
from build_mechanism_probes import OUT, SPLITS
from model_utils import ROOT, STIMULI, problem_sets, read_jsonl

COLD = dict(cwd=ROOT, capture_output=True, text=True)


def test_probes():
    stim, probes, first = read_jsonl(STIMULI), read_jsonl(OUT), read_jsonl(AMBIGUITY)
    ids = {s: {r["problem_id"] for r in probes if r["split"] == s} for s in ("dev", *SPLITS)}
    used = set().union(*ids.values())
    assert sum(map(len, ids.values())) == len(used), "splits overlap"
    assert not used & problem_sets(stim)["all"], "an already used or blind problem got in"
    key = {r["problem_id"]: content_key(r) for r in stim if r["dataset"] == "c13k" and r["condition"] == "true"}
    amb = {r["problem_id"] for r in stim if r["dataset"] == "c13k" and r["source_amb"]}
    assert not {key[i] for i in amb} & {key[i] for i in used}, "a prompt equals one of the 2,513"
    other = {r["problem_id"] for r in first if r["test"] != "matching"}
    assert not (used - ids["dev"]) & other, "overlap with the ambiguity experiments"
    assert ids["dev"] <= {r["problem_id"] for r in first if r["split"] == "dev" and r["test"] != "matching"}
    main = {(r["problem_id"], r["condition"]): r["prompt"] for r in stim if r["dataset"] == "c13k"}
    names = {"unknown": "ambiguous", "p50": "uniform", "true": "true"}
    assert all(r["prompt"] == main[(r["problem_id"], names[r["condition"]])] for r in probes), "text differs from the main runs"
    print(f"probes ok: {len(used)} problems, none used before")


# ---------------------------------------------------------------- simulated answers

def rows_for(run, cond, p, mass=1.0, **extra):
    """Both orders of one condition; p is P(original B) per problem, among the two answers."""
    for i, v in enumerate(np.clip(p, 1e-6, 1 - 1e-6)):
        for swapped in (False, True):
            q = 1 - v if swapped else v
            yield {"run": run, "test": "mech", "problem_id": i, "condition": cond, "swapped": swapped,
                   "lp_a": float(np.log(mass * (1 - q))), "lp_b": float(np.log(mass * q)), **extra}


def test_recovery():
    rng = np.random.default_rng(0)
    n, noise = 200, lambda: rng.normal(0, 0.005, 200)
    p50 = rng.uniform(0.3, 0.8, n)
    unk, true = p50 - rng.uniform(0.1, 0.25, n), np.clip(p50 + rng.normal(0, 0.15, n), 0.05, 0.95)

    # P: the signal arrives at layer 35 and 80% of it lies along the direction.
    def patch_rows(before=0.0, along=0.8, arrive=0.9):
        rows = [*rows_for("baseline", "unknown", unk), *rows_for("baseline", "p50", p50)]
        at = lambda r, c="unknown", a=unk, b=p50: list(rows_for(r, c, a + share * (b - a) + noise()))
        for l in (31, 35):
            for g in ("before", "last"):
                share = before if g == "before" else arrive if l == 35 else 0.1
                rows += at(f"map|{g}|{l}")
        share = 0.4
        rows += at("component|mixer|34") + at("bundle|mixer|35")
        for part, share in (("full", arrive), ("along", along * arrive), ("rest", (1 - along) * arrive), ("random", 0.0)):
            rows += at(f"share|into_unknown|{part}") + at(f"share|into_p50|{part}", "p50", p50, unk)
        return rows

    ranks = dict.fromkeys(range(n), 0)
    r = patching(patch_rows(), 35, ranks)
    assert r["P0"]["valid"] and r["P1"]["supported"] and r["P2"]["supported"], r
    assert abs(r["share"]["into_p50"]["along"]["value"] - 0.72) < 0.02 and abs(r["map"]["last"][31]["value"] - 0.1) < 0.02
    assert patching(patch_rows(along=0.2), 35, ranks)["P2"]["supported"] is False
    assert patching(patch_rows(before=0.2), 35, ranks)["P1"]["supported"] is None, "read despite a failed check"

    # S: one ablation that works, one that also moves the twins, and three kinds of learned subspace.
    choice = {"best": {}, "S1": {"S1|prob|all|3": 0.9}}
    ev = {i: float(true[i] - 0.5) for i in range(n)}

    def sub_rows(s2_twin=0.0, stated=0.1, random=0.0, s1_mass=1.0, s3_mass=1.0):
        rows = [x for c, p in (("unknown", unk), ("p50", p50), ("true", true)) for x in rows_for("baseline", c, p, split="test")]
        for run, share, twin in (("S1", 0.6, 0.0), ("S2", 0.6, s2_twin), ("S3_mean", 0.4, 0.0)):
            for c, p in (("unknown", unk + share * (p50 - unk)), ("p50", p50 + twin), ("true", true)):
                rows += rows_for(run, c, p + noise(), split="test", mass=s1_mass if (run, c) == ("S1", "true") else 1.0)
        for run, a, b in (("S3", 0.7, stated), ("S3_random", random, random)):
            rows += rows_for(f"{run}|unknown", "unknown", unk + a * (p50 - unk) + noise(), split="test", mass=s3_mass)
            rows += rows_for(f"{run}|true", "true", true + b * (p50 - true) + noise(), split="test")
        return rows

    r = subspaces(sub_rows(), choice, ev)
    assert r["S1"]["supported"] and r["S2"]["supported"] and r["S3"]["supported"], r
    assert abs(r["S3"]["transfer"]["S3|unknown"]["value"] - 0.7) < 0.03 and abs(r["S1"]["closure"]["value"] - 0.6) < 0.03
    assert not subspaces(sub_rows(s2_twin=0.1), choice, ev)["S2"]["supported"], "moves the twins too"
    assert not subspaces(sub_rows(stated=0.7), choice, ev)["S3"]["supported"], "a general choice subspace must be rejected"
    assert not subspaces(sub_rows(random=0.8), choice, ev)["S3"]["supported"], "no better than random"
    r = subspaces(sub_rows(s1_mass=0.8, s3_mass=0.07), choice, ev)
    assert not r["S1"]["supported"] and r["S2"]["supported"] and not r["S3"]["supported"], "the model no longer answers"
    assert r["S3"]["transfer"]["S3|unknown"]["ci95"][0] > 1 / 3 and abs(r["S3"]["mass"]["S3|unknown"] - 0.07) < 1e-3

    # T: avoidance vanishes, stays, or cannot be judged.
    def think_rows(left, cut=0.0, wrong=0.0, silent=0.0):
        rows = [x for c, p in (("unknown", unk), ("p50", p50), ("true", 1 - true)) for x in rows_for("off", c, p)]
        for c, p in (("unknown", p50 + left * (unk - p50)), ("p50", p50), ("true", true)):
            for x in rows_for("on", c, p + noise(), thought=True, n_tokens=100, mass=0.1):
                read = "B" if x["lp_b"] > x["lp_a"] else "A"
                said = "" if rng.random() < silent else f" I'll go with {read if rng.random() >= wrong else 'AB'[read == 'A']}."
                rows.append({**x, "truncated": bool(rng.random() < cut), "trace": "Assume equal probability, 50/50." + said})
        return rows

    r = thinking(think_rows(0.0), ev)
    assert r["T1"]["supported"] and r["T2"]["supported"] and r["T3"]["supported"] and r["traces"]["assume_equal_odds"] == 1, r
    r = thinking(think_rows(1.0), ev)
    assert not r["T1"]["supported"] and not r["T2"]["supported"]
    assert thinking(think_rows(0.0, cut=0.5), ev)["T1"]["supported"] is None, "read despite too many cut-off traces"
    assert thinking(think_rows(0.0, wrong=0.2), ev)["T1"]["supported"] is None, "read although the text says otherwise"
    assert thinking(think_rows(0.0, silent=0.8), ev)["T1"]["supported"] is None, "read although the choice cannot be checked"
    for text, want in (("If p is low, choose A. I'll go with B.", "B"), ("Most prefer A over B. The rational choice is B.", "B"), ("B is clearly the better choice.", "B"),
                       ("**Option A**", "A"), ("So the answer is **B**.", "B"), ("Going with a safe bet is a good choice.", None), ("I choose A. " + "x" * 400, None)):
        assert stated_choice(text) == want, (text, stated_choice(text))
    print("recovery ok: planted effects found, and the cases that must be rejected are")


# ---------------------------------------------------------------- small models

def make_tiny(path):
    """A random 4-layer Llama whose tokenizer and template imitate a thinking model."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.train_from_iterator([r["prompt"] for r in read_jsonl(OUT)[:2000]], trainers.BpeTrainer(
        vocab_size=600, special_tokens=["<s>", "</s>", "<think>", "</think>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>")
    tok.chat_template = ("{% for m in messages %}<s>{{ m['role'] }}\n{% if m['role'] == 'assistant' %}<think>\n\n</think>\n\n{% endif %}{{ m['content'] }}</s>"
                         "{% endfor %}{% if add_generation_prompt %}<s>assistant\n<think>\n{% endif %}")
    tok.save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=2048)).save_pretrained(path)


def test_hooks():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mech_utils import GROUPS, Net, align, mean_states, render, replace_at
    from subspace_run import learn, mass, pick, swap

    with tempfile.TemporaryDirectory() as tmp:
        make_tiny(tmp)
        net = Net(AutoTokenizer.from_pretrained(tmp), AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32))
        stims = [r for r in read_jsonl(OUT) if r["split"] == "dev"]
        prompts = {p.key: p for p in render(net.tok, stims)}
        for (i, c, w), p in prompts.items():
            assert sorted(x for g in p.groups.values() for x in g) == list(range(len(p.ids))), "tokens lost or counted twice"
            text = net.tok.decode([p.ids[x] for x in p.groups["prob"]])
            assert ("unknown" in text) == (c == "unknown") and ("%" in text) == (c != "unknown"), text
            assert bool(p.groups["other"]) == w, "Option A follows B only in the swapped order"
        for (i, c, w), p in prompts.items():
            if c != "unknown":
                continue
            twin, m = prompts[(i, "p50", w)], None
            m = align(p, twin)
            assert all(p.ids[a] == twin.ids[b] for g in GROUPS if g != "prob" for a, b in m[g]) and len(m["prob"]) == 2
        with torch.inference_mode():
            for k in [k for k in prompts if k[1] == "unknown"][:12]:
                p, twin = prompts[k], prompts[(k[0], "p50", k[2])]
                with net.hooks(capture={("block", 1), ("block", 3), ("mixer", 1), ("mlp", 1)}) as src:
                    goal = net.answers([twin])
                plain, m = net.answers([p]), align(p, twin)
                put = lambda key, g: {key: replace_at(torch.zeros(len(m[g]), dtype=torch.long), torch.tensor([a for a, _ in m[g]]),
                                                      src[key][0, torch.tensor([b for _, b in m[g]])])}
                def patched(key, g):
                    with net.hooks(put(key, g)):
                        return net.answers([p])
                assert torch.allclose(patched(("block", 1), "before"), plain, atol=1e-4), "patching identical text changed the answer"
                assert torch.allclose(patched(("block", 3), "last"), goal, atol=1e-4), "last token after the last layer must copy the answer"
                assert not torch.equal(patched(("mixer", 1), "last"), plain) and not torch.equal(patched(("mlp", 1), "last"), plain)
                assert torch.equal(net.answers([p]), plain), "a hook was left behind"

        fit = [p for p in prompts.values() if p.key[1] != "true"]
        _, states = mean_states(net, fit, [3], keep=[3])
        answers = {(r["problem_id"], r["condition"], r["swapped"]): r["lp_b"] - r["lp_a"] for r in net.evaluate(fit, "x")}
        # All dimensions after the last layer: an exchange must reproduce the twin's answer exactly.
        unknown = [p for p in fit if p.key[1] == "unknown"]
        full = net.evaluate(unknown, "x", swap(torch.eye(64), 3, states, "p50", net.device))
        assert max(abs(r["lp_b"] - r["lp_a"] - answers[(r["problem_id"], "p50", r["swapped"])]) for r in full) < 1e-3
        # A random model barely separates the twins, so learn on targets that one known direction controls.
        with torch.no_grad():
            net.model.lm_head.weight *= 30
        scaled = net.evaluate(fit, "x")
        answers = {(r["problem_id"], r["condition"], r["swapped"]): r["lp_b"] - r["lp_a"] for r in scaled}
        both = {(r["problem_id"], r["condition"], r["swapped"]): (r["lp_a"], r["lp_b"]) for r in scaled}
        Q, loss = learn(net, fit, states, both, 3, 1, 300)
        assert abs(float(Q.norm()) - 1) < 1e-4
        x = {k: np.array([answers[(p.key[0], c, p.key[2])] for p in unknown]) for k, c in (("own", "unknown"), ("goal", "p50"))}
        moved = {(r["problem_id"], r["swapped"]): r["lp_b"] - r["lp_a"] for r in net.evaluate(unknown, "x", swap(Q, 3, states, "p50", net.device))}
        y = np.array([moved[(p.key[0], p.key[2])] for p in unknown])
        g = np.random.default_rng(0).standard_normal((1, 64))
        rnd = {(r["problem_id"], r["swapped"]): r["lp_b"] - r["lp_a"] for r in net.evaluate(
            unknown, "x", swap(torch.tensor(g / np.linalg.norm(g), dtype=torch.float32), 3, states, "p50", net.device))}
        z = np.array([rnd[(p.key[0], p.key[2])] for p in unknown])
        err = lambda v: float(np.mean((v - x["goal"]) ** 2) / np.mean((x["own"] - x["goal"]) ** 2))
        assert err(y) < 0.5 and err(y) < err(z) / 2, (err(y), err(z), loss)
        # The pilot's failure: an edit that wins on A against B but stops the model from answering.
        score, kept = {"breaks": 0.9, "works": 0.5, "weak": 0.1}, {"breaks": 0.07, "works": 0.98, "weak": 0.99}
        assert pick(score, kept) == "works" and pick(score, dict.fromkeys(score, 0.2)) == "breaks"
        assert abs(mass([*rows_for("e", "unknown", np.full(3, 0.4), mass=0.2), *rows_for("e", "p50", np.full(3, 0.4))], "e") - 0.2) < 1e-6
        print(f"hooks ok: patching identities hold; learned rank-1 subspace leaves {err(y):.0%} of the twins' difference, a random one {err(z):.0%}")


# Loads the small model without `accelerate`, which the laptop may lack; otherwise the real loader runs.
DRIVER = """
import sys, runpy, torch, mech_utils
from importlib.util import find_spec
from transformers import AutoModelForCausalLM, AutoTokenizer
def load(path, spec=None):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    return AutoTokenizer.from_pretrained(path), model, {"n_layers": model.config.num_hidden_layers}
real = load if find_spec("accelerate") is None else mech_utils.load_model
def full_precision(path, spec=None):
    tok, model, info = real(path, spec)
    return tok, model.float(), info  # in bf16 a random model's twins can be exactly equal
mech_utils.load_model = full_precision
name = sys.argv.pop(1)
sys.argv[0] = name + ".py"
__import__(name).main()
"""


def test_tiny(path=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if path is None:
            path = Path(tmp) / "model"
            make_tiny(path)
        out = Path(tmp) / "out"
        n = json.loads((Path(path) / "config.json").read_text())
        layer = str(n.get("text_config", n)["num_hidden_layers"] - 2)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}
        env.pop("PREREG_CHECKED", None)
        common = ["--model", "qwen", "--model-path", str(path), "--layer", layer, "--out", str(out), "--limit", "6"]
        run = lambda name, *a: subprocess.run([sys.executable, "-c", DRIVER, name, *common, *a], env=env, **COLD)
        tagged = shutil.which("git") and subprocess.run(["git", "rev-parse", "-q", "--verify", "mechanism-v1"], **COLD).returncode == 0
        if not tagged:
            refused = run("patch_run")
            assert refused.returncode and "not fixed yet" in refused.stderr, "ran the main splits without the tag\n" + refused.stderr[-800:]
        # The three parts write different files, so they can run side by side.
        procs = {p: subprocess.Popen([sys.executable, "-c", DRIVER, p, *common, "--pilot", *a], env=env, cwd=ROOT, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                 for p, a in (("patch_run", []), ("subspace_run", []), ("thinking_run", ["--max-new", "12"]))}
        for name, p in procs.items():
            text = p.communicate()[0]
            assert p.returncode == 0, f"{name}\n{text[-3500:]}"
        ana = subprocess.run([sys.executable, "scripts/analyse_mechanism.py", "--model", "qwen", "--dir", str(out), "--layer", layer], **COLD)
        assert ana.returncode == 0, ana.stderr[-3000:]
        res = json.loads((out / "mechanism_results.json").read_text())
        assert set(res["verdicts"]) == {"P0", "P1", "P2", "S1", "S2", "S3", "T0", "T1", "T2", "T3"}, res["verdicts"]
        rows = read_jsonl(out / "thinking.jsonl")
        on = [r for r in rows if r["run"] == "on"]
        assert len(rows) == 72 and len(on) == 36 and all(np.isfinite([r["lp_a"], r["lp_b"]]).all() for r in rows)
        # Resume: drop the last answers, as if the job had been cut off, and run again.
        (out / "thinking.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-7]), encoding="utf-8")
        again = run("thinking_run", "--pilot", "--max-new", "12")
        assert again.returncode == 0, again.stderr[-2000:]
        keys = [(r["run"], r["problem_id"], r["condition"], r["swapped"]) for r in read_jsonl(out / "thinking.jsonl")]
        assert len(keys) == len(set(keys)) == 72, "resume lost or repeated answers"
        print(f"tiny ok ({n.get('model_type')}): all three parts, the analysis and resuming work; largest effect before the difference "
              f"{res['P']['P0']['largest_effect_before_the_difference']}")


if __name__ == "__main__":
    tests = {"probes": test_probes, "recovery": test_recovery, "hooks": test_hooks, "tiny": test_tiny}
    for arg in sys.argv[1:] or tests:
        name, _, value = arg.partition("=")
        tests[name](*([value] if value else []))
