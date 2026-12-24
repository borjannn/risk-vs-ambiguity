"""E: which sparse-autoencoder features turn "unknown" into avoidance. Design: SAE_EXPERIMENT.md.

Screens all features on sae_fit (change between twins times gradient), measures the best 50 one at a
time on sae_select, and tests the best 10 once on sae_test.

Writes outputs/<model>/sae_<main|pilot>/: answers.jsonl, scores.jsonl (how much the 10 features
change per prompt) and features.json (choice, and the material for naming them).
Usage: uv run --group ml scripts/sae_run.py --model qwen35base [--pilot]
"""

import json
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from build_ambiguity_probes import PHRASINGS
from build_sae_probes import OUT as PROBES
from mech_utils import GROUPS, Net, batches, log, records, render, replace_at, save, start, unit
from model_utils import ROOT, build_prompt_texts, read_jsonl
from subspace_run import closure
from thinking_run import Plain

BASE_SAE = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
SAES = {"qwen35base": BASE_SAE, "qwen35": BASE_SAE, "qwen35big": "Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100"}
SENTENCES = ROOT / "probes" / "sae_sentences.jsonl"
POOL, SETS, MAIN_SET, DRAWS, BATCH = 50, (1, 3, 10, 30), 10, 5, 16


class SAE:
    """Qwen-Scope TopK autoencoder: codes = the k largest of relu(x W_enc' + b_enc), x ~ codes W_dec' + b_dec."""

    def __init__(self, path, device):
        w = torch.load(path, map_location="cpu", weights_only=True)
        self.k = json.loads((Path(path).parent / "config.json").read_text())["k"]
        self.enc, self.dec, self.b_enc, self.b_dec = (w[n].to(device, torch.float32) for n in ("W_enc", "W_dec", "b_enc", "b_dec"))
        self.n, self.d = self.enc.shape
        assert self.dec.shape == (self.d, self.n), "unexpected SAE layout"
        self.norm = self.dec.norm(dim=0)

    def encode(self, x):
        val, idx = torch.relu(x.float() @ self.enc.T + self.b_enc).topk(self.k, dim=-1)
        return torch.zeros(*x.shape[:-1], self.n, device=x.device).scatter_(-1, idx, val)

    def decode(self, codes):
        return codes @ self.dec.T + self.b_dec


def sae_file(model, layer, path):
    if path:
        return Path(path)
    from huggingface_hub import hf_hub_download
    hf_hub_download(SAES[model], "config.json")
    return Path(hf_hub_download(SAES[model], f"layer{layer}.sae.pt"))


def align_tokens(x, y):
    """Position pairs from the first difference to the end. Equal text pairs up; where the text
    differs, the last token of one version meets the last token of the other."""
    n = 0
    while x[n] == y[n]:
        n += 1
    out = []
    for op, i, i2, j, j2 in SequenceMatcher(None, x[n:], y[n:], autojunk=False).get_opcodes():
        if op == "equal":
            out += [(n + i + k, n + j + k) for k in range(i2 - i)]
        elif op == "replace":
            out.append((n + i2 - 1, n + j2 - 1))
    return out


class Exchange:
    """One batch of twins: states and feature codes of both at the matching tokens."""

    def __init__(self, net, sae, layer, pairs):
        self.net, self.sae, self.key = net, sae, ("block", layer)
        self.base, twin = [b for b, _ in pairs], [t for _, t in pairs]
        tri = [(r, i, j) for r, (b, t) in enumerate(pairs) for i, j in align_tokens(b.ids, t.ids)]
        self.r, self.i, j = (torch.tensor(x, device=net.device) for x in zip(*tri))
        with torch.inference_mode():
            with net.hooks(capture={self.key}) as own:
                net.answers(self.base)
            with net.hooks(capture={self.key}) as src:
                net.answers(twin)
        own, src = own[self.key], src[self.key]
        self.x, y = own[self.r, self.i].float(), src[self.r, j].float()
        self.full = y - self.x
        self.codes = sae.encode(self.x)
        self.change = sae.encode(y) - self.codes          # [tokens, features], twin minus own
        self.last = (own[:, -1].float(), src[:, -1].float())

    def run(self, name, delta):
        with self.net.hooks({self.key: replace_at(self.r, self.i, self.x + delta)}):
            return records(name, self.base, self.net.answers(self.base))

    def part(self, features):
        return self.change[:, features] @ self.sae.dec[:, features].T

    def slope(self):
        """d logit(original Option B) / d state, at the same tokens."""
        leaf = {}

        def hook(h):
            leaf["h"] = h.detach().clone().requires_grad_(True)
            return leaf["h"]
        with torch.enable_grad(), self.net.hooks({self.key: hook}):
            lp = self.net.answers(self.base)
            sign = torch.tensor([-1.0 if p.swapped else 1.0 for p in self.base], device=lp.device)
            grad = torch.autograd.grad(((lp[:, 1] - lp[:, 0]) * sign).sum(), leaf["h"])[0]
        return grad[self.r, self.i].float()

    def per_prompt(self, token_values):
        return torch.zeros(len(self.base), device=self.x.device).index_add_(0, self.r, token_values)


def twins(prompts, base, twin):
    by = {p.key: p for p in prompts}
    pairs = [(p, by[(p.key[0], twin, p.key[2])]) for p in prompts if p.key[1] == base]
    return batches(pairs, lambda x: (len(x[0].ids), len(x[1].ids)), BATCH)


def matched_sets(chosen, banned, change, active, seed=0):
    """DRAWS sets of other features; each member changes about as much as the chosen one it stands for."""
    order = [int(f) for f in np.argsort(-change) if active[f] and int(f) not in banned]
    rng, sets = np.random.default_rng(seed), []
    for _ in range(DRAWS):
        free, picked = list(order), []
        for f in chosen:
            near = sorted(free, key=lambda g: abs(change[g] - change[f]))[:20]
            picked.append(int(rng.choice(near)))
            free.remove(picked[-1])
        sets.append(picked)
    return sets


def material(net, sae, layer, features, select):
    """Where the features are active, on which sentences, and the words they push towards."""
    F, key = torch.tensor(features, device=net.device), ("block", layer)

    def codes(batch):
        with torch.inference_mode(), net.hooks(capture={key}) as store:
            net.answers(batch)
        return torch.stack([sae.encode(h)[:, F] for h in store[key]]).cpu().numpy()

    where = {}
    for batch in batches(select, lambda p: len(p.ids), BATCH):
        for p, c in zip(batch, codes(batch)):
            for g in GROUPS:
                if p.groups[g]:
                    # The first token has an extreme norm, which the SAE was not trained on.
                    where.setdefault((p.key[1], g), []).append(c[[i for i in p.groups[g] if i]].mean(0))
    sentences = read_jsonl(SENTENCES)
    items = [Plain(net.tok, {"problem_id": s["id"], "condition": s["group"]}, False, s["text"]) for s in sentences]
    peak = {p.key[0]: c[1:].max(0) for batch in batches(items, lambda p: len(p.ids), BATCH) for p, c in zip(batch, codes(batch))}
    words = (net.model.get_output_embeddings().weight.float() @ sae.dec[:, F]).topk(12, dim=0).indices.T.tolist()
    out = {}
    for n, f in enumerate(features):
        ranked = sorted(sentences, key=lambda s: -peak[s["id"]][n])
        out[f] = {
            "active_in_prompt": {f"{c} / {g}": round(float(np.mean([v[n] for v in vs])), 3) for (c, g), vs in sorted(where.items())},
            "sentence_groups": {g: round(float(np.mean([peak[s["id"]][n] for s in sentences if s["group"] == g])), 3)
                                for g in dict.fromkeys(s["group"] for s in sentences)},
            "top_sentences": [[s["text"], round(float(peak[s["id"]][n]), 3)] for s in ranked[:5] if peak[s["id"]][n] > 0],
            "pushes_towards": [net.tok.decode([t]) for t in words[n]]}
    return out


def main():
    args, out, layer, _, problems, tok, model = start("sae", lambda ap: ap.add_argument("--sae-path", help="local layer file, next to its config.json"),
                                                      tag="sae-v1", probes=PROBES, folder="sae")
    if (out / "answers.jsonl").exists():
        return log("answers.jsonl exists, nothing to do")
    assert args.sae_path or args.model in SAES, f"no SAE is known for {args.model}"
    net = Net(tok, model)
    sae = SAE(sae_file(args.model, layer, args.sae_path), net.device)
    log(f"SAE: {sae.n} features, {sae.k} active")
    plain = lambda stims: [Plain(tok, s, w, t) for s, w, t in build_prompt_texts(tok, stims)]

    # 1. Screen on sae_fit.
    fit = plain(problems("sae_fit", ("unknown", "p50")))
    effect, size, signed = (torch.zeros(sae.n, device=net.device) for _ in range(3))
    diff = torch.zeros(sae.d, device=net.device)
    for batch in twins(fit, "unknown", "p50"):
        ex = Exchange(net, sae, layer, batch)
        effect += (ex.change * (ex.slope() @ sae.dec)).sum(0)
        size += ex.change.abs().sum(0) * sae.norm
        signed -= ex.change.sum(0)                         # unknown minus twin
        diff += (ex.last[0] - ex.last[1]).sum(0)
    effect, size, signed = (x.cpu().numpy() / (len(fit) / 2) for x in (effect, size, signed))
    d = torch.tensor(unit(diff.cpu().numpy()), device=net.device)
    pool = [int(f) for f in np.argsort(-effect)[:POOL]]
    log(f"screened on {len(fit)} prompts, {int((size > 0).sum())} features change between the twins")

    # 2. Measure one at a time on sae_select.
    chosen_on = problems("sae_select", ("unknown", "p50"))
    select = plain(chosen_on)
    rows = net.evaluate(select, "baseline")
    for batch in twins(select, "unknown", "p50"):
        ex = Exchange(net, sae, layer, batch)
        with torch.inference_mode():
            for f in pool:
                rows += ex.run(f"single|{f}", ex.part([f]))
    single = {f: closure([r for r in rows if r["run"] == "baseline" or r["run"] == f"single|{f}"], f"single|{f}") for f in pool}
    ranking = sorted(pool, key=lambda f: -single[f])
    ten = ranking[:MAIN_SET]
    others = matched_sets(ten, set(pool), size, size > 0)
    log(f"chosen: {[(f, round(single[f], 3)) for f in ten]}")

    # 3. Test once on sae_test.
    test = plain(problems("sae_test", (*PHRASINGS, "p50", "outcomes_p50", "chances_p50", "some_p50", "about", "true")))
    answers, scores = net.evaluate(test, "baseline"), []
    # Reconstruction, and how much of the state's variance it keeps (first token left alone, as above).
    seen = {"n": 0, "sum": 0, "square": 0.0, "error": 0.0}

    def rebuild(h):
        x = h[:, 1:].float().flatten(0, 1)
        y = sae.decode(sae.encode(x))
        seen["n"] += len(x)
        seen["sum"] = seen["sum"] + x.double().sum(0)
        seen["square"] += float(x.double().square().sum())
        seen["error"] += float((x - y).double().square().sum())
        return torch.cat([h[:, :1], y.view(h.shape[0], -1, h.shape[2]).to(h.dtype)], dim=1)
    answers += net.evaluate([p for p in test if p.key[1] in ("unknown", "p50")], "rebuilt", lambda b: {("block", layer): rebuild}, BATCH)
    variance = seen["square"] - float((seen["sum"] ** 2).sum()) / seen["n"]
    sign = torch.tensor(np.sign(signed[ten]), device=net.device, dtype=torch.float32) * sae.norm[ten]
    todo = {**{k: t for k, (_, t) in PHRASINGS.items()}, "true": "p50", "about": "p50"}
    for cond, twin in todo.items():
        for batch in twins(test, cond, twin):
            ex = Exchange(net, sae, layer, batch)
            with torch.inference_mode():
                score = ex.per_prompt(-ex.change[:, ten] @ sign)
                scores += [{"problem_id": p.key[0], "condition": cond, "swapped": p.swapped, "score": round(float(s), 5)} for p, s in zip(ex.base, score)]
                if cond == "about":
                    continue
                runs = {"full": ex.full, "direction": (ex.full @ d)[:, None] * d, f"top{MAIN_SET}": ex.part(ten)}
                if cond == "unknown":
                    runs |= {"all_features": ex.change @ sae.dec.T, **{f"top{k}": ex.part(ranking[:k]) for k in SETS},
                             **{f"matched{n}": ex.part(s) for n, s in enumerate(others)}}
                for name, delta in runs.items():
                    answers += ex.run(name, delta)
        log(f"tested: {cond}")

    about = material(net, sae, layer, ten, render(tok, chosen_on))
    cos = (sae.dec[:, ten].T @ d / sae.norm[ten]).tolist()
    features = [{"feature": f, "restores_alone_on_select": round(single[f], 4), "estimated_effect": round(float(effect[f]), 5),
                 "higher_in": "unknown" if signed[f] > 0 else "50%", "cosine_with_direction": round(c, 4), **about[f]} for f, c in zip(ten, cos)]
    save(out / "scores.jsonl", scores)
    (out / "features.json").write_text(json.dumps({
        "layer": layer, "variance_explained": round(1 - seen["error"] / variance, 4), "features": features, "matched_sets": others,
        "ranking": ranking, "single": {str(f): round(v, 4) for f, v in single.items()}}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save(out / "answers.jsonl", answers)


if __name__ == "__main__":
    main()
