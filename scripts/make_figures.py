"""Paper figures (task 32), as vector PDFs in paper/figures/.

Reads only the committed summaries in results/, never raw records. The 452 human-comparison
problems appear in fig_human alone, through job 3's registered output.

  fig_behavior      ambiguity gap and hedged gap per model
  fig_layers        mean-ablation closure by layer on the select split, one panel per model
  fig_dose          closure against ablation weight and steering strength on the confirm split
  fig_human         models vs. people on both benchmarks, and steering toward the human value
  fig_probability   H3B probe readout by layer, uniform vs. ambiguous versions

Usage: uv run --with matplotlib scripts/make_figures.py [--png DIR]   (--png: previews)
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "results" / "local"
OUT = ROOT / "paper" / "figures"
NAMES = {"qwen": "Qwen3.8-27B", "gemma": "Gemma-4-31B", "qwen35": "Qwen3.5-9B", "qwen35base": "Qwen3.5-9B-Base",
         "llama": "Llama-3.1-8B"}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WIDTH = 6.3  # inches: the paper's text width

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8, "lines.markersize": 5,
    "pdf.fonttype": 42,
})


def load(model, name):
    return json.loads((LOCAL / model / name).read_text())


def errs(mean, ci):
    return [[mean - ci[0]], [ci[1] - mean]]


def reference(ax, y, text=None, x=0.99):
    ax.axhline(y, color=INK2, lw=1.1, ls=(0, (5, 3)), zorder=1)
    if text:
        ax.text(x, y, text, transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=INK2, fontsize=7)


def fig_behavior():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    for y, m in enumerate(NAMES):
        h = load(m, "analysis.json")["behavior"]["hedged_twin"]
        for key, color, marker, label in (("ambiguous_minus_uniform", BLUE, "o", "Probability unknown"),
                                          ("hedged_minus_uniform", ORANGE, "D", "Approximate (“about 50%”)")):
            v = {"mean": 100 * h[key]["mean"], "ci95": [100 * c for c in h[key]["ci95"]]}
            ax.errorbar(v["mean"], y, xerr=errs(v["mean"], v["ci95"]), fmt=marker, color=color, ms=6, elinewidth=1.4,
                        label=label if y == 0 else None)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(NAMES)), NAMES.values())
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in choosing the tested option vs. the uniform twin (percentage points)")
    fig.legend(loc="outside upper center", ncols=2)
    return fig


def fig_layers():
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.0), sharey=True, layout="constrained")
    for ax, m in zip(axes, NAMES):
        c = load(m, "causal.json")
        layers = sorted(map(int, c["select"]))
        s = [c["select"][str(l)] for l in layers]
        ax.fill_between(layers, [e["closure_ci95"][0] for e in s], [e["closure_ci95"][1] for e in s], color=BLUE, alpha=0.18, lw=0)
        ax.plot(layers, [e["closure"] for e in s], color=BLUE, lw=1.5)
        best = int(c["selected_layer"])
        ax.plot(best, c["select"][str(best)]["closure"], "o", color=BLUE, ms=6, mec="white", mew=1.2)
        y = c["select"][str(best)]["closure"] + 0.06
        ax.text(best, 0.37 if 0.2 < y < 0.37 else y, f"layer {best}", ha="center", color=INK, fontsize=7)  # clear the threshold line
        ax.axhline(0, color=AXIS, lw=1)
        reference(ax, 1 / 3)  # the registered threshold, named in the caption
        ax.set_title(NAMES[m])
        ax.set_xlim(0, c["meta"]["n_layers"])
        ax.set_ylim(-0.4, 0.8)
    axes[0].set_ylabel("Share of gap closed")
    fig.supxlabel("Decoder layer", color=INK2, fontsize=8)
    return fig


def fig_dose():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True, layout="constrained")
    style = {"qwen": (BLUE, "o", 3), "gemma": (ORANGE, "D", 3)}
    first_other = True
    for m in ("qwen35", "qwen35base", "llama", "qwen", "gemma"):
        color, marker, z = style.get(m, (GRAY, None, 2))
        label = NAMES[m] if m in style else ("Further models (exploratory)" if first_other else None)
        first_other = first_other and m in style
        conf = load(m, "causal.json")["confirm"]
        zero = {"closure": 0.0, "closure_ci95": [0.0, 0.0]}
        for ax, pts in ((axes[0], [(0, zero)] + [(e["w"], e) for e in conf["ablate_mean"]]),
                        (axes[1], sorted([(0, zero)] + [(e["alpha"], e) for e in conf["steer"]], key=lambda p: p[0]))):
            x, y = [p[0] for p in pts], [p[1]["closure"] for p in pts]
            if m in style:
                err = [[p[1]["closure"] - p[1]["closure_ci95"][0] for p in pts], [p[1]["closure_ci95"][1] - p[1]["closure"] for p in pts]]
                ax.errorbar(x, y, yerr=err, color=color, marker=marker, mec="white", mew=0.8, elinewidth=1.2, zorder=z,
                            label=label if ax is axes[0] else None)
            else:
                ax.plot(x, y, color=color, lw=1.3, zorder=z, label=label if ax is axes[0] else None)
    for ax in axes:
        ax.axhline(0, color=AXIS, lw=1)
    reference(axes[0], 1 / 3, "registered threshold 1/3", x=0.42)
    axes[0].set(title="Mean ablation", xlabel="Ablation weight $w$", ylabel="Share of gap closed", xticks=[0, 0.25, 0.5, 0.75, 1])
    axes[1].set(title="Steering", xlabel=r"Steering strength $\alpha$ (positive adds ambiguity)", xticks=[-2, -1, 0, 1, 2])
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def fig_probability():
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True, layout="constrained")
    outcomes = json.loads((LOCAL / "prereg_outcomes.json").read_text())
    for ax, m in zip(axes, ("qwen", "gemma")):
        with (LOCAL / m / "layers.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["state"]) > 0]
        x = [int(r["state"]) for r in rows]
        ax.axhspan(0.45, 0.55, color=GRID, lw=0, zorder=0)
        for c, color, label in (("ambiguous", BLUE, "Ambiguous version"), ("uniform", ORANGE, "Uniform twin (stated 50%)")):
            ax.plot(x, [float(r[f"h3b_readout_{c}_mean"]) for r in rows], color=color, lw=1.6, label=label if m == "qwen" else None)
        h = outcomes[m]["H3B"]
        ax.plot(h["state"], h["readout_ambiguous"], "o", color=BLUE, ms=6.5, mec="white", mew=1.2,
                label="Registered layer" if m == "qwen" else None)
        for y in (0, 1):
            ax.axhline(y, color=INK2, lw=1, ls=(0, (5, 3)), zorder=1)
        ax.set(title=NAMES[m], xlabel="Residual state")
    axes[0].set_ylabel("Probability read out by the probe")
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def fig_human():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), layout="constrained", width_ratios=[1.25, 1, 1])
    bench = {"c13k": "choices13k", "cpc18": "CPC18"}
    res = {m: load(m, "human_comparison.json")["amendment1"] for m in ("qwen", "gemma")}
    ax = axes[0]
    for x, ds in enumerate(bench):
        for dx, color, marker, name, e in ((-0.2, INK, "s", "People", res["qwen"][ds]["direct"]["human"]),
                                           (0.0, BLUE, "o", NAMES["qwen"], res["qwen"][ds]["direct"]["model"]),
                                           (0.2, ORANGE, "D", NAMES["gemma"], res["gemma"][ds]["direct"]["model"])):
            mean, ci = 100 * e["mean"], [100 * c for c in e["ci95"]]
            ax.errorbar(x + dx, mean, yerr=errs(mean, ci), fmt=marker, color=color, ms=6, elinewidth=1.4, label=name if x == 0 else None)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set(xticks=[0, 1], xticklabels=bench.values(), xlim=(-0.5, 1.5), title="Attitude to ambiguity", ylabel="Percentage points")
    ax.grid(axis="x", visible=False)
    for ax, (ds, name) in zip(axes[1:], bench.items()):
        for m, color, marker in (("qwen", BLUE, "o"), ("gemma", ORANGE, "D")):
            c = load(m, "steer_human.json")["curves"][ds]
            y = [100 * e["attitude"] for e in c]
            err = [[v - 100 * e["attitude_ci95"][0] for v, e in zip(y, c)], [100 * e["attitude_ci95"][1] - v for v, e in zip(y, c)]]
            ax.errorbar([e["alpha"] for e in c], y, yerr=err, color=color, marker=marker, mec="white", mew=0.8, lw=1.6, elinewidth=1)
        human = 100 * res["qwen"][ds]["direct"]["human"]["mean"]
        reference(ax, human)
        ax.text(0.98, human + 0.5, f"people {human:+.1f}", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=INK2, fontsize=7)
        ax.set(title=f"Steering, {name}", xlabel=r"$\alpha$", xticks=[-2, -1, 0, 1])
    for ax in axes:
        ax.set_ylim(-36, 6)
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", type=Path, help="also write PNG previews to this directory")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for f in (fig_behavior, fig_layers, fig_dose, fig_probability, fig_human):
        fig = f()
        fig.savefig(OUT / f"{f.__name__}.pdf", metadata={"CreationDate": None})
        if args.png:
            fig.savefig(args.png / f"{f.__name__}.png", dpi=130)
        plt.close(fig)
        print(f.__name__)


if __name__ == "__main__":
    main()
