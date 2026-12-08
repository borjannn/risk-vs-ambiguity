"""Apply the frozen pre-registration rules (tag prereg-v1) to job 1 and job 2 outputs.

Reads results/local/<model>/{layers.csv, analysis.json, causal.json} and the job 1 answers in
data/local/<model>/records.jsonl (the unintervened baseline for the capability check).
Writes results/local/prereg_outcomes.json.
Usage: uv run scripts/prereg_outcomes.py
"""

import csv
import json

import numpy as np

from causal import split
from model_utils import ROOT, STIMULI, problem_sets, read_jsonl

MODELS = ("qwen", "gemma")


def f(x):
    return None if x in (None, "", "nan") else float(x)


def baseline_ev_share(model, confirm_ids, stim_by_id):
    """Share of `true` twins on which the higher-EV option is chosen, without intervention."""
    p = {}
    for r in read_jsonl(ROOT / "data" / "local" / model / "records.jsonl"):
        if r["dataset"] == "c13k" and r["condition"] == "true" and r["problem_id"] in confirm_ids:
            a, b = (lp for _, lp in r["top_logprobs"])
            pb = 1 / (1 + np.exp(a - b))
            p.setdefault(r["problem_id"], []).append(1 - pb if r["swapped"] else pb)
    ids = sorted(p)
    ev = np.array([stim_by_id[f"c13k-{i}-true"]["ev_B_true"] - stim_by_id[f"c13k-{i}-true"]["ev_A"] for i in ids])
    pt = np.array([np.mean(p[i]) for i in ids])
    return float(((pt > 0.5) == (ev > 0)).mean())


def main():
    rows = read_jsonl(STIMULI)
    stim_by_id = {r["stim_id"]: r for r in rows}
    confirm_ids = split(problem_sets(rows)["analysis"])["confirm"]
    out = {}
    for m in MODELS:
        d = ROOT / "results" / "local" / m
        layers = {int(r["state"]): r for r in csv.DictReader(open(d / "layers.csv", encoding="utf-8"))}
        causal = json.loads((d / "causal.json").read_text())
        layer = causal["selected_layer"]
        state = layers[layer + 1]  # the direction is fitted at the output of layer l = residual state l + 1

        # H3A
        primary = causal["primary_test"]
        w1 = next(e for e in causal["confirm"]["ablate_mean"] if e["w"] == 1.0)
        base_ev = baseline_ev_share(m, confirm_ids, stim_by_id)
        surgical = w1["mass_ambiguous"] >= 0.9 and w1.get("mass_true", 1) >= 0.9 and base_ev - w1["true_higher_ev_share"] <= 0.10
        h3a_a = f(state["dom_auc_length_removed"]) >= 0.75
        h3a = {
            "selected_layer": layer,
            "a_auc_raw": f(state["dom_auc"]), "a_auc_length_removed": f(state["dom_auc_length_removed"]),
            "a_control_auc": f(state["dom_control_auc"]), "a_cos_with_length": f(state["cos_direction_length"]),
            "a_passes": h3a_a,
            "b_closure": primary["closure"], "b_closure_ci95": primary["closure_ci95"], "b_passes": primary["passes"],
            "capability": {"mass_ambiguous": w1["mass_ambiguous"], "mass_true": w1.get("mass_true"),
                           "higher_ev_share_baseline": round(base_ev, 4), "higher_ev_share_ablated": w1["true_higher_ev_share"],
                           "surgical": surgical},
            "supported": bool(h3a_a and primary["passes"] and surgical),
        }

        # H3B: layer with the best held-out R² on the true twins (never uses the ambiguous readout).
        best = max(layers.values(), key=lambda r: f(r["h3b_r2_on_true"]) or -9)
        ci = json.loads((d / "analysis.json").read_text())["activations"]["per_state"][int(best["state"])]["h3b_readout_ambiguous_ci90"]
        valid = f(best["h3b_r2_on_true"]) >= 0.5 and 0.45 <= f(best["h3b_readout_uniform_mean"]) <= 0.55
        h3b = {"state": int(best["state"]), "r2_on_true": f(best["h3b_r2_on_true"]),
               "readout_uniform": f(best["h3b_readout_uniform_mean"]), "readout_hedged": f(best["h3b_readout_hedged_mean"]),
               "readout_ambiguous": f(best["h3b_readout_ambiguous_mean"]), "readout_ambiguous_ci90": ci,
               "readout_ambiguous_sd": f(best["h3b_readout_ambiguous_sd"]),
               "probe_valid": valid, "supported": bool(valid and 0.45 <= ci[0] and ci[1] <= 0.55)}

        # H3D at the H3A layer.
        h3d = {"hedged_share": f(state["h3d_hedged_share"]), "supported": f(state["h3d_hedged_share"]) <= 0.5,
               "ellsberg_hedged_share_secondary": f(state.get("ellsberg_hedged_share"))}
        out[m] = {"H3A": h3a, "H3B": h3b, "H3D": h3d}
    (ROOT / "results" / "local" / "prereg_outcomes.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
