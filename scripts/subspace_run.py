"""S: directions at other tokens, over several layers, and learned subspaces. Design:
MECHANISM_EXPERIMENTS.md. Everything is fitted on sub_fit, chosen on sub_select and then run once
on sub_test.

Writes outputs/<model>/mechanism_<main|pilot>/: subspace.jsonl (answers on sub_select and sub_test),
subspace_choice.json (what was chosen and why) and das.npz (the learned subspaces).
Usage: uv run --group ml scripts/subspace_run.py --model gemma [--pilot]
"""

import json

import numpy as np
import torch

from analyse_ambiguity import average_orders
from mech_utils import Net, batches, log, mean_states, render, replace_at, save, set_projection, start, unit

PLACES = ("last", "b_end", "prob")
WIDTHS = (3, 5, 9, 17)
RANKS = (1, 8)
STEPS, PILOT_STEPS, BATCH, LR = 400, 40, 8, 0.02
MIN_MASS = 0.9  # job 2's capability check: mean P(A) + P(B) under the edit
SWAPS = (("unknown", "p50"), ("true", "p50"))  # (version that is run, version the state comes from)


def closure(rows, run):
    """Share of the unknown-vs-p50 gap closed by `run`, on the prompts in `rows`."""
    data = average_orders([r for r in rows if r["run"] in ("baseline", run)])
    ids = sorted({k[2] for k in data})
    m = lambda who, c: np.mean([data[(who, "mech", i, c)]["p"] for i in ids])
    return float((m(run, "unknown") - m("baseline", "unknown")) / (m("baseline", "p50") - m("baseline", "unknown")))


def mass(rows, run):
    """Lowest mean P(A) + P(B) over the versions that `run` was applied to."""
    by = {}
    for r in rows:
        if r["run"] == run:
            by.setdefault(r["condition"], []).append(np.exp(r["lp_a"]) + np.exp(r["lp_b"]))
    return float(min(np.mean(v) for v in by.values()))


def pick(scores, masses):
    """The best score among the edits under which the model still answers; if there is none, the
    best of all, which then fails the rule."""
    return max([k for k in scores if masses[k] >= MIN_MASS] or scores, key=scores.get)


def transfer(rows, run, base, source):
    """Slope of the answer's shift on the full difference between the two versions, across problems."""
    data = average_orders([r for r in rows if r["run"] in ("baseline", run)])
    ids = sorted({k[2] for k in data})
    p = lambda who, c: np.array([data[(who, "mech", i, c)]["p"] for i in ids])
    x, y = p("baseline", source) - p("baseline", base), p(run, base) - p("baseline", base)
    return float(x @ y / (x @ x))


def swap(Q, layer, states, source, device):
    """Edits that exchange the part of the last token's state inside Q for that of version `source`."""
    def edits(batch):
        src = torch.tensor(np.stack([states[(layer, p.key[0], source, p.key[2])] for p in batch]), device=device)

        def fn(h):
            hf, q = h[:, -1].float(), Q.to(h.device)
            new = hf + ((src - hf) @ q.T) @ q
            return torch.cat([h[:, :-1], new.to(h.dtype)[:, None]], dim=1)
        return {("block", layer): fn}
    return edits


def learn(net, prompts, states, answers, layer, rank, steps, seed=0):
    """Distributed alignment search: orthonormal rows Q such that exchanging the Q part of the last
    token's state between the twins exchanges their answers, in both directions: the choice between
    A and B, and the probability of answering A or B at all. `answers` holds (log P(A), log P(B)).
    Without the second part, training can push the model to states in which it no longer answers."""
    d = len(next(iter(states.values())))
    torch.manual_seed(seed)
    W = torch.randn(d, rank, device=net.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W], lr=LR)
    other = {"unknown": "p50", "p50": "unknown"}
    # Batches share the token length and the version that is run.
    todo = batches([prompts[i] for i in np.random.default_rng(seed).permutation(len(prompts))], lambda p: (len(p.ids), p.key[1]), BATCH)
    order, losses = np.random.default_rng(seed + 1), []
    with torch.enable_grad():
        for step in range(steps):
            batch = todo[order.integers(len(todo))]
            Q = torch.linalg.qr(W)[0].T
            source = other[batch[0].key[1]]
            goal = torch.tensor([answers[(p.key[0], source, p.key[2])] for p in batch], device=net.device, dtype=torch.float32)
            with net.hooks(swap(Q, layer, states, source, net.device)(batch)):
                lp = net.answers(batch)
            choice = torch.nn.functional.binary_cross_entropy_with_logits(lp[:, 1] - lp[:, 0], torch.sigmoid(goal[:, 1] - goal[:, 0]))
            log_mass, want = torch.logsumexp(lp, dim=1), torch.logsumexp(goal, dim=1).exp()
            log_rest = torch.log((1 - log_mass.exp()).clamp_min(1e-6))
            loss = choice - (want * log_mass + (1 - want) * log_rest).mean()
            opt.zero_grad()
            loss.backward()
            for g in opt.param_groups:
                g["lr"] = LR * (1 - step / steps)  # W has unit-variance entries, so this is a relative step
            opt.step()
            losses.append(float(loss.detach()))
    k = max(1, steps // 10)
    return torch.linalg.qr(W.detach())[0].T, [round(float(np.mean(losses[:k])), 4), round(float(np.mean(losses[-k:])), 4)]


def main():
    args, out, chosen, job2, problems, tok, model = start("subspace")
    if (out / "subspace.jsonl").exists():
        return log("subspace.jsonl exists, nothing to do")
    net = Net(tok, model)
    n = net.n_layers
    candidates = [l for l in job2["candidate_layers"] if l < n - 1] if args.layer is None else list(range(n - 1))
    das_layers = sorted({l for l in (chosen - 8, chosen - 4, chosen, chosen + 4) if 0 <= l < n - 1})
    around = lambda w: [l for l in range(chosen - w // 2, chosen + w // 2 + 1) if 0 <= l < n - 1]

    fit = render(tok, problems("sub_fit", ("unknown", "p50")))
    sel = render(tok, problems("sub_select", ("unknown", "p50", "true")))
    test = render(tok, problems("sub_test", ("unknown", "p50", "true")))
    means, states = mean_states(net, fit, sorted({*candidates, *das_layers, *around(max(WIDTHS))}), PLACES, keep=das_layers)
    # A layer where the twins do not differ has no direction (only happens in small random models).
    flat = {l for l in {k[0] for k in means} for p in PLACES if np.linalg.norm(means[(l, p, "unknown")] - means[(l, p, "p50")]) <= 1e-8}
    candidates = [l for l in candidates if l not in flat]
    log(f"directions fitted on {len(fit)} prompts" + (f"; no direction at layers {sorted(flat)}" if flat else ""))
    fit_answers = {(r["problem_id"], r["condition"], r["swapped"]): (r["lp_a"], r["lp_b"]) for r in net.evaluate(fit, "fit")}
    states.update(mean_states(net, sel, das_layers, keep=das_layers)[1])
    states.update(mean_states(net, test, das_layers, keep=das_layers)[1])

    def ablate(layer, place, own_only):
        q = unit(means[(layer, place, "unknown")] - means[(layer, place, "p50")])[None]
        target = q @ means[(layer, place, "p50")]
        return lambda batch: {("block", layer): set_projection(q, target, [[p.place[place]] for p in batch] if own_only else None)}

    def ablate_many(layers):
        one = [ablate(l, "last", False) for l in layers if l not in flat]
        return lambda batch: {k: f for e in one for k, f in e(batch).items()}

    sel_rows = net.evaluate(sel, "baseline")
    choice = {"S1": {}, "S2": {}, "S3": {}, "mass": {}, "losses": {}}
    for l in candidates:
        for place in PLACES:
            for own in (False, True):
                name = f"S1|{place}|{'own' if own else 'all'}|{l}"
                sel_rows += net.evaluate([p for p in sel if p.key[1] != "true"], name, ablate(l, place, own))
                choice["S1"][name], choice["mass"][name] = round(closure(sel_rows, name), 4), round(mass(sel_rows, name), 4)
    for w in WIDTHS:
        name = f"S2|{w}"
        sel_rows += net.evaluate([p for p in sel if p.key[1] != "true"], name, ablate_many(around(w)))
        choice["S2"][name], choice["mass"][name] = round(closure(sel_rows, name), 4), round(mass(sel_rows, name), 4)
    log(f"S1 and S2 chosen from {choice['S1'] | choice['S2']}")
    Qs = {}
    for l in das_layers:
        for k in RANKS:
            name = f"S3|{l}|{k}"
            Qs[name], choice["losses"][name] = learn(net, fit, states, fit_answers, l, k, PILOT_STEPS if args.pilot else STEPS)
            sel_rows += net.evaluate([p for p in sel if p.key[1] == "unknown"], name, swap(Qs[name], l, states, "p50", net.device))
            only = [r for r in sel_rows if r["run"] == "baseline" or r["condition"] == "unknown"]
            choice["S3"][name], choice["mass"][name] = round(transfer(only, name, "unknown", "p50"), 4), round(mass(sel_rows, name), 4)
            log(f"{name}: loss {choice['losses'][name]}, transfer on select {choice['S3'][name]}, A+B mass {choice['mass'][name]}")

    # The probability words cannot be chosen: editing them nearly rewrites the prompt.
    best = {"S1": pick({k: v for k, v in choice["S1"].items() if "|prob|" not in k}, choice["mass"]),
            "S2": pick(choice["S2"], choice["mass"]), "S3": pick(choice["S3"], choice["mass"])}
    choice["best"] = best
    log(f"chosen: {best}")

    rows = net.evaluate(test, "baseline")
    _, place, own, l = best["S1"].split("|")
    rows += net.evaluate(test, "S1", ablate(int(l), place, own == "own"))
    rows += net.evaluate(test, "S2", ablate_many(around(int(best["S2"].split("|")[1]))))
    l, k = map(int, best["S3"].split("|")[1:])
    Q = Qs[best["S3"]]
    R = torch.linalg.qr(torch.tensor(np.random.default_rng(1).standard_normal((Q.shape[1], k)), dtype=torch.float32))[0].T.to(net.device)
    for name, q in (("S3", Q), ("S3_random", R)):
        for base, source in SWAPS:
            rows += net.evaluate([p for p in test if p.key[1] == base], f"{name}|{base}", swap(q, l, states, source, net.device))
    # The learned subspace under job 2's intervention: its projection set to the twins' mean, last token only.
    q = Q.cpu().numpy()
    rows += net.evaluate(test, "S3_mean", lambda batch: {("block", l): set_projection(q, q @ means[(l, "last", "p50")], [[p.place["last"]] for p in batch])})

    np.savez(out / "das.npz", **{k.replace("|", "_"): v.cpu().numpy() for k, v in Qs.items()})
    (out / "subspace_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    save(out / "subspace.jsonl", [{**r, "split": "select"} for r in sel_rows] + [{**r, "split": "test"} for r in rows])


if __name__ == "__main__":
    main()
