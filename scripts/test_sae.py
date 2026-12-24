"""Checks for the sparse-autoencoder experiment (SAE_EXPERIMENT.md). No GPU needed.

  probes    blinding, splits, and no overlap with the other experiments
  recovery  simulated answers with a known truth, including the cases that must be rejected
  exact     identities with an autoencoder that is perfect by construction: rebuilding changes
            nothing, exchanging every feature equals exchanging the state, and the screen finds the
            features that really move the answer
  tiny      the script end to end on a small random model; `tiny=PATH` uses another one

Usage: uv run --group ml scripts/test_sae.py [probes] [recovery] [exact] [tiny | tiny=PATH]
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from analyse_sae import analyse
from build_ambiguity_probes import OUT as AMBIGUITY
from build_ambiguity_probes import PHRASINGS, content_key
from build_mechanism_probes import OUT as MECHANISM
from build_sae_probes import OUT, SPLITS
from model_utils import ROOT, STIMULI, problem_sets, read_jsonl
from test_mechanism import COLD, DRIVER, make_tiny, rows_for


def test_probes():
    stim, probes = read_jsonl(STIMULI), read_jsonl(OUT)
    ids = {s: {r["problem_id"] for r in probes if r["split"] == s} for s in ("dev", *SPLITS)}
    used = set().union(*ids.values())
    assert sum(map(len, ids.values())) == len(used), "splits overlap"
    assert not used & problem_sets(stim)["all"], "an already used or blind problem got in"
    key = {r["problem_id"]: content_key(r) for r in stim if r["dataset"] == "c13k" and r["condition"] == "true"}
    amb = {r["problem_id"] for r in stim if r["dataset"] == "c13k" and r["source_amb"]}
    assert not {key[i] for i in amb} & {key[i] for i in used}, "a prompt equals one of the 2,513"
    others = {r["problem_id"] for r in read_jsonl(AMBIGUITY) if r["test"] != "matching"} | {r["problem_id"] for r in read_jsonl(MECHANISM)}
    assert not (used - ids["dev"]) & others and ids["dev"] <= others, "overlap with the other experiments"
    main = {(r["problem_id"], r["condition"]): r["prompt"] for r in stim if r["dataset"] == "c13k"}
    names = {"unknown": "ambiguous", "p50": "uniform", "true": "true"}
    assert all(r["prompt"] == main[(r["problem_id"], names[r["condition"]])] for r in probes if r["condition"] in names), "text differs from the main runs"
    print(f"probes ok: {len(used)} problems, none used before")


def test_recovery():
    rng, n = np.random.default_rng(0), 200
    p50 = rng.uniform(0.3, 0.8, n)
    unk, true = p50 - rng.uniform(0.1, 0.25, n), np.clip(p50 + rng.normal(0, 0.15, n), 0.05, 0.95)

    def simulate(ten=0.6, matched=0.05, others=0.5, stated=0.1, kept=0.95, about=0.2, mass=1.0, stated_mass=1.0, rebuilt_mass=1.0):
        noise = lambda: rng.normal(0, 0.005, n)
        base = {**{t: p50 for _, t in PHRASINGS.values()}, **{k: unk for k in PHRASINGS}, "true": true}
        rows = [r for c, p in base.items() for r in rows_for("baseline", c, p, mass=0.89)]
        rows += [*rows_for("rebuilt", "unknown", p50 + kept * (unk - p50) + noise(), mass=0.89 * rebuilt_mass), *rows_for("rebuilt", "p50", p50 + noise(), mass=0.89)]
        for k in (*PHRASINGS, "true"):
            share = {"unknown": ten, "true": stated}.get(k, others)
            for run, s in (("full", 1.0), ("direction", 0.4), ("top10", share)):
                left = {"unknown": mass, "true": stated_mass}.get(k, 1.0) if run == "top10" else 1.0
                rows += rows_for(run, k, base[k] + s * (p50 - base[k]) + noise(), mass=0.89 * left)
        for run, s in (("all_features", 0.9), ("top1", 0.2), ("top3", 0.4), ("top30", 0.7), *((f"matched{i}", matched) for i in range(5))):
            rows += rows_for(run, "unknown", unk + s * (p50 - unk) + noise(), mass=0.89)
        scores = [{"problem_id": i, "condition": c, "swapped": w, "score": s} for i in range(n) for w in (False, True) for c, s in (("unknown", 2.0), ("about", 2.0 * about))]
        return analyse(rows, scores, {"layer": 19, "variance_explained": 0.8})

    r = simulate()
    assert r["verdicts"] == {"E0": True, "E1": True, "E2": True, "E3": True, "E4": True}, r["verdicts"]
    assert abs(r["restoration"]["top10"]["value"] - 0.6) < 0.02 and abs(r["E3"]["transfer"]["true"]["value"] - 0.1) < 0.03
    assert abs(r["E0"]["gap_kept"]["value"] - 0.95) < 0.02
    v = lambda **k: simulate(**k)["verdicts"]
    assert v(matched=0.62)["E1"] is False, "no better than matched features"
    assert v(ten=0.2)["E1"] is False, "below job 2's bar"
    assert v(others=0.1)["E2"] is False, "tied to the word"
    assert v(stated=0.6)["E3"] is False, "a general preference must be rejected"
    assert v(about=0.9)["E4"] is False, "also moves for vague numbers"
    assert v(ten=0.0, others=0.0, stated=0.0) == {"E0": True, "E1": False, "E2": False, "E3": False, "E4": True}, "nothing there, nothing claimed"
    assert v(mass=0.5) == {"E0": True, "E1": False, "E2": False, "E3": False, "E4": True}, "the model no longer answers"
    assert v(stated_mass=0.5)["E3"] is False and v(stated_mass=0.5)["E1"] is True
    assert set(v(rebuilt_mass=0.5).values()) == {False, None}, "the reconstruction stops the model from answering"
    assert set(v(kept=0.5).values()) == {False, None}, "read despite a failed reconstruction"
    print("recovery ok: planted effects found, and the cases that must be rejected are")


def make_sae(path, layer, d, exact, rotate=False):
    """+x and -x of every axis as two features: relu + top d is then a perfect autoencoder."""
    import torch
    g = torch.Generator().manual_seed(0)
    q = torch.linalg.qr(torch.randn(d, d, generator=g))[0] if rotate else torch.eye(d)
    enc = torch.cat([q, -q])
    torch.save({"W_enc": enc, "W_dec": enc.T.clone(), "b_enc": torch.zeros(2 * d), "b_dec": torch.zeros(d)}, Path(path) / f"layer{layer}.sae.pt")
    (Path(path) / "config.json").write_text(json.dumps({"k": d if exact else d // 4}))
    return Path(path) / f"layer{layer}.sae.pt"


def test_exact():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mech_utils import Net
    from model_utils import build_prompt_texts
    from sae_run import SAE, Exchange, align_tokens, matched_sets, twins
    from thinking_run import Plain

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        make_tiny(tmp)
        net = Net(AutoTokenizer.from_pretrained(tmp), AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32))
        with torch.no_grad():
            net.model.lm_head.weight *= 30  # a random model hardly tells the twins apart
        L = 2
        (Path(tmp) / "sae").mkdir()
        sae = SAE(make_sae(Path(tmp) / "sae", L, 64, True, rotate=True), net.device)
        x = torch.randn(7, 64)
        assert torch.allclose(sae.decode(sae.encode(x)), x, atol=1e-5)

        stims = [r for r in read_jsonl(OUT) if r["split"] == "dev"][:11 * 12]
        prompts = [Plain(net.tok, s, w, t) for s, w, t in build_prompt_texts(net.tok, stims)]
        by = {p.key: p for p in prompts}
        for k, (_, t) in PHRASINGS.items():
            for p in (p for p in prompts if p.key[1] == k):
                q = by[(p.key[0], t, p.key[2])]
                m = align_tokens(p.ids, q.ids)
                assert m[-1] == (len(p.ids) - 1, len(q.ids) - 1), "last tokens must meet"
                assert all(a < b and c < d for (a, c), (b, d) in zip(m, m[1:])), "out of order"
        logit = lambda rows: np.array([(r["lp_b"] - r["lp_a"]) * (-1 if r["swapped"] else 1) for r in rows])
        some = list(range(0, 128, 3))  # features measured one by one
        effect, single, twin_diff, n = 0, 0, [], 0
        prompts = [p for p in prompts if p.key[1] in ("unknown", "p50") and p.key[0] in {s["problem_id"] for s in stims[:5 * 12]}]
        for batch in twins(prompts, "unknown", "p50"):
            ex = Exchange(net, sae, L, batch)
            slope = ex.slope()
            est = ex.change * (slope @ sae.dec)
            with torch.inference_mode():
                nothing, state = logit(ex.run("x", ex.full * 0)), logit(ex.run("x", ex.full))
                every = logit(ex.run("x", ex.change @ sae.dec.T))
                assert np.allclose(nothing, logit(net.evaluate(ex.base, "x"))[: len(nothing)], atol=1e-3), "an empty exchange changed the answer"
                assert np.allclose(state, every, atol=1e-3), "all features must equal the whole state"
                assert np.allclose(state, logit(ex.run("x", ex.part(range(40)) + ex.part(range(40, 128)))), atol=1e-3)
                single = single + np.array([(logit(ex.run("x", ex.part([f]))) - nothing).sum() for f in some])
                # Slope check: a small step along the full difference changes the answer as the gradient says.
                step = logit(ex.run("x", 0.01 * ex.full)) - nothing
                want = 0.01 * ex.per_prompt((slope * ex.full).sum(1)).numpy()
                twin_diff += list(zip(step, want))
            effect = effect + est.sum(0).numpy()[some]
            n += len(batch)
        step, want = map(np.array, zip(*twin_diff))
        r = np.corrcoef(effect, single)[0, 1]
        assert np.corrcoef(step, want)[0, 1] > 0.99, "gradient is wrong"
        assert r > 0.9, f"the screen does not predict the measured effect (r = {r:.2f})"
        change = np.arange(200.0)
        sets = matched_sets([50, 51, 52], {50, 51, 52, 53}, change, change > 0)
        drawn = {f for s in sets for f in s}
        assert len(sets) == 5 and all(len(set(s)) == 3 for s in sets) and not drawn & {0, 50, 51, 52, 53} and max(abs(f - 51) for f in drawn) < 15
        print(f"exact ok: identities hold on {n} pairs; estimated and measured feature effects correlate at {r:.2f}")


def test_tiny(path=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if path is None:
            path = Path(tmp) / "model"
            make_tiny(path)
        cfg = json.loads((Path(path) / "config.json").read_text())
        cfg = cfg.get("text_config", cfg)
        layer, out = cfg["num_hidden_layers"] - 2, Path(tmp) / "out"
        (Path(tmp) / "sae").mkdir()
        sae = make_sae(Path(tmp) / "sae", layer, cfg["hidden_size"], False)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}
        env.pop("PREREG_CHECKED", None)
        cmd = [sys.executable, "-c", DRIVER, "sae_run", "--model", "qwen35base", "--model-path", str(path), "--layer", str(layer), "--out", str(out),
               "--limit", "2", "--sae-path", str(sae)]
        tagged = shutil.which("git") and subprocess.run(["git", "rev-parse", "-q", "--verify", "sae-v1"], **COLD).returncode == 0
        procs = [subprocess.Popen(c, env=env, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for c in ([cmd + ["--pilot"]] if tagged else [cmd + ["--pilot"], cmd])]
        done = [(*p.communicate(), p.returncode) for p in procs]
        assert done[0][2] == 0, done[0][0][-1500:] + done[0][1][-3500:]
        if not tagged:
            assert done[1][2] and "not fixed yet" in done[1][1], "ran the main splits without the tag\n" + done[1][1][-800:]
        ana = subprocess.run([sys.executable, "scripts/analyse_sae.py", "--model", "qwen35base", "--dir", str(out)], **COLD)
        assert ana.returncode == 0, ana.stderr[-3000:]
        res = json.loads((out / "sae_results.json").read_text())
        info = json.loads((out / "features.json").read_text(encoding="utf-8"))
        assert set(res["verdicts"]) == {"E0", "E1", "E2", "E3", "E4"} and len(info["features"]) == 10 and len(info["matched_sets"]) == 5
        assert all(len(f["sentence_groups"]) == 8 and len(f["pushes_towards"]) == 12 for f in info["features"])
        rows = read_jsonl(out / "answers.jsonl")
        assert np.isfinite([[r["lp_a"], r["lp_b"]] for r in rows]).all() and info["variance_explained"] < 1
        print(f"tiny ok ({cfg.get('model_type')}): run and analysis work, {len(rows)} answers, variance explained {info['variance_explained']}")


if __name__ == "__main__":
    tests = {"probes": test_probes, "recovery": test_recovery, "exact": test_exact, "tiny": test_tiny}
    for arg in sys.argv[1:] or tests:
        name, _, value = arg.partition("=")
        tests[name](*([value] if value else []))
