"""P: trace the avoidance to its source by activation patching. Design: MECHANISM_EXPERIMENTS.md.

Runs the `unknown` prompt with the state at one place taken from its `p50` twin: a position map of
the residual stream, single attention / MLP outputs at the last token, and the split of the last
token's state into the part along the ambiguity direction and the rest.

Writes outputs/<model>/mechanism_<main|pilot>/patch.jsonl (one answer per prompt and run).
Usage: uv run --group ml scripts/patch_run.py --model qwen [--pilot]
"""

import numpy as np
import torch

from mech_utils import GROUPS, Net, align, batches, log, mean_states, records, render, replace_at, save, start, unit

MAP_PROBLEMS = 150
FIT_PROBLEMS = 400
BATCH = 16


def map_layers(n, chosen):
    wide = range(int(0.30 * n), int(0.85 * n) + 1, 2)
    return sorted({l for l in [*wide, *range(chosen - 4, chosen + 2)] if 0 <= l < n - 1})


def main():
    args, out, chosen, _, problems, tok, model = start("patch")
    if (out / "patch.jsonl").exists():
        return log("patch.jsonl exists, nothing to do")
    net = Net(tok, model)
    layers = map_layers(net.n_layers, chosen)
    window = [l for l in range(chosen - 12, chosen + 9) if 0 <= l < net.n_layers]
    bundle = [l for l in range(chosen - 3, chosen + 1) if l >= 0]

    means, _ = mean_states(net, render(tok, problems("sub_fit", ("unknown", "p50"), FIT_PROBLEMS)), [chosen])
    d = torch.tensor(unit(means[(chosen, "last", "unknown")] - means[(chosen, "last", "p50")]), device=net.device)
    g = torch.tensor(unit(np.random.default_rng(0).standard_normal(len(d))), device=net.device, dtype=torch.float32)

    prompts = {p.key: p for p in render(tok, problems("patch", ("unknown", "p50")))}
    pairs = [(p, prompts[(k[0], "p50", k[2])]) for k, p in prompts.items() if k[1] == "unknown"]
    capture = {("block", l) for l in [*layers, chosen]} | {(k, l) for k in ("mixer", "mlp") for l in window}
    log(f"{len(pairs)} pairs, {len(layers)} map layers, {len(window)} component layers")

    out_rows = []
    todo = batches(pairs, lambda x: (len(x[0].ids), len(x[1].ids)), BATCH)
    with torch.inference_mode():
        for n_batch, batch in enumerate(todo):
            base, twin = [b for b, _ in batch], [t for _, t in batch]
            with net.hooks(capture=capture) as src:
                out_rows += records("baseline", twin, net.answers(twin))
            with net.hooks(capture={("block", chosen)}) as own:
                out_rows += records("baseline", base, net.answers(base))
            maps = [align(b, t) for b, t in batch]

            def positions(group):
                tri = [(r, i, j) for r, m in enumerate(maps) for i, j in m[group]]
                return [torch.tensor(x, device=net.device) for x in zip(*tri)] if tri else None

            def run(name, edits, prompts=base):
                with net.hooks(edits):
                    out_rows.extend(records(name, prompts, net.answers(prompts)))

            # 1. Position map, on the first MAP_PROBLEMS problems (whole batches, filtered in the analysis).
            if any(b.stim["rank"] < MAP_PROBLEMS for b in base):
                for group in GROUPS:
                    where = positions(group)
                    for l in layers:
                        # No token in this group (Option A stands before B): patching changes nothing.
                        run(f"map|{group}|{l}", {("block", l): replace_at(where[0], where[1], src[("block", l)][where[0], where[2]])} if where else None)

            # 2. Components at the last token, one at a time, then the four layers up to the chosen one.
            r, i, j = positions("last")
            put = lambda key: {key: replace_at(r, i, src[key][r, j])}
            for l in window:
                for kind in ("mixer", "mlp"):
                    run(f"component|{kind}|{l}", put((kind, l)))
            for name, kinds in (("mixer", ("mixer",)), ("mlp", ("mlp",)), ("both", ("mixer", "mlp"))):
                run(f"bundle|{name}|{chosen}", {k: f for l in bundle for kind in kinds for k, f in put((kind, l)).items()})

            # 3. The direction's share, in both directions of the exchange.
            key = ("block", chosen)
            b_state, t_state = own[key][r, i].float(), src[key][r, j].float()
            for name, x, delta, to in (("into_unknown", b_state, t_state - b_state, (base, i)), ("into_p50", t_state, b_state - t_state, (twin, j))):
                along = (delta @ d)[:, None] * d
                for part, v in (("full", delta), ("along", along), ("rest", delta - along), ("random", (delta @ g)[:, None] * g)):
                    run(f"share|{name}|{part}", {key: replace_at(r, to[1], x + v)}, to[0])
            if n_batch % 10 == 0:
                log(f"batch {n_batch + 1}/{len(todo)}, {len(out_rows)} answers")
    save(out / "patch.jsonl", out_rows)


if __name__ == "__main__":
    main()
