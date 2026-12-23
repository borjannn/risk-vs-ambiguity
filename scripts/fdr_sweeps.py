"""Task 30: Benjamini-Hochberg correction (q = .05) of the per-layer tests in the sweeps.

The pre-registration promises this for every per-layer test. Two families per model:
  link     Spearman rho of projection gap vs. behavioral logit gap at each residual state
           (results/local/<model>/layers.csv); two-sided p from rho and the number of problems
  closure  mean-ablation closure at each candidate layer on the select split (causal.json);
           two-sided p from a normal approximation, with the SE taken from the bootstrap 95% CI
Uses committed summaries of the analysis set only; never reads the 452 human-comparison problems.

Writes results/fdr_sweeps.json, with uncorrected and corrected results side by side.
Usage: uv run scripts/fdr_sweeps.py
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

LOCAL = Path(__file__).resolve().parent.parent / "results" / "local"
MODELS = ("qwen", "gemma", "llama", "qwen35", "qwen35base")
Q = 0.05


def family(rows):
    """Add p_bh and the two significance flags to rows that carry a raw `p`."""
    adj = stats.false_discovery_control([r["p"] for r in rows], method="bh")
    for r, a in zip(rows, adj):
        r["p_bh"] = float(a)
        r["sig_uncorrected"], r["sig_bh"] = bool(r["p"] < Q), bool(a <= Q)
    return {"tests": len(rows), "significant_uncorrected": sum(r["sig_uncorrected"] for r in rows),
            "significant_bh": sum(r["sig_bh"] for r in rows), "rows": rows}


def main():
    out = {}
    for m in MODELS:
        n = json.loads((LOCAL / m / "analysis.json").read_text())["activations"]["problems"]
        link = []
        with (LOCAL / m / "layers.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rho = float(r["link_spearman_projgap_logitgap"] or "nan")
                if math.isnan(rho):
                    continue  # state 0 (embeddings of the last token): identical for all prompts
                t = rho * math.sqrt((n - 2) / (1 - rho**2))
                link.append({"state": int(r["state"]), "rho": rho, "p": float(2 * stats.t.sf(abs(t), n - 2))})
        closure = []
        for layer, s in json.loads((LOCAL / m / "causal.json").read_text())["select"].items():
            lo, hi = s["closure_ci95"]
            se = (hi - lo) / (2 * stats.norm.ppf(0.975))
            p = float(2 * stats.norm.sf(abs(s["closure"]) / se)) if se > 0 else 1.0
            closure.append({"layer": int(layer), "closure": s["closure"], "ci95": [lo, hi], "p": p})
        out[m] = {"n_problems_link": n, "link": family(link), "closure_select": family(closure)}
        for name in ("link", "closure_select"):
            f = out[m][name]
            lost = [r.get("state", r.get("layer")) for r in f["rows"] if r["sig_uncorrected"] and not r["sig_bh"]]
            print(f"{m:11s} {name:15s} tests {f['tests']:3d}  p<.05 {f['significant_uncorrected']:3d}  BH {f['significant_bh']:3d}  lost {lost}")
    path = LOCAL.parent / "fdr_sweeps.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
