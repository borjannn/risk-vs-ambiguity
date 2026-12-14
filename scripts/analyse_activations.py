"""Analyses of one model's local run (outputs/<model>/): behavior, then the activation cache.

Behavior (all orders averaged, as in task 15):
  - the task 15 gaps, recomputed on the local bf16 run (full_run.analyse, unchanged)
  - agreement with the hosted run, question by question (results/full_answers.csv)
  - the hedged twin, CPC18 and the synthetic Ellsberg set
  - token-length balance across conditions (task 12)

Activations, at every residual state, on the 1,961-problem analysis set only (the pilot and
the 452 blind human-comparison problems are left out). Problems are split into 5 folds, and
everything is fitted on 4 folds and scored on the held-out one:
  - H3A  diff-of-means direction (ambiguous - uniform twin): held-out AUC and paired accuracy,
         plus a shuffled-label control (labels swapped within a random half of the problems),
         and a length control (cosine with a token-count direction, AUC with it projected out)
  - H3A  logistic probe on the same contrast with the same control (every 4th state)
  - H3B  ridge probe for the stated probability of B's better outcome, trained on the `true`
         twins of two-outcome problems, read out on the ambiguous, uniform and hedged versions
  - H3D  projection of the hedged twin on the diff-of-means direction, as a share of the
         ambiguous projection (both relative to the uniform twin); the same on the synthetic
         Ellsberg set with a direction fitted on all analysis problems
  - link between each problem's projection gap and its behavioral logit gap

Writes outputs/<model>/analysis.json and outputs/<model>/layers.csv.
Usage: uv run --group ml scripts/analyse_activations.py --model qwen [--out DIR]
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score

from model_utils import MODELS, ROOT, STIMULI, bf16_to_f32, open_acts, output_dir, problem_sets, read_jsonl

N_FOLDS = 5
N_BOOT = 2000
PROBE_EVERY = 4
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- helpers

def boot_ci(x, stat=np.mean):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    return [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])]


def summary(x):
    x = np.asarray(x, dtype=float)
    return {"mean": round(float(x.mean()), 4), "ci95": boot_ci(x), "sd": round(float(x.std(ddof=1)), 4), "n": int(len(x))}


def p_tested(rec):
    """P(original Option B) from a record, undoing the swap."""
    a, b = (lp for _, lp in rec["top_logprobs"])
    p_b = 1 / (1 + np.exp(a - b))
    return 1 - p_b if rec["swapped"] else p_b


def logit_tested(rec):
    a, b = (lp for _, lp in rec["top_logprobs"])
    return a - b if rec["swapped"] else b - a


# ---------------------------------------------------------------- behavior

def behavior(model_key, records, rows, sets):
    import full_run  # the task 15 analysis, reused as is

    stim_by_id = {r["stim_id"]: r for r in rows}
    uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    main3 = [r for r in records if r["dataset"] == "c13k" and r["condition"] in ("ambiguous", "true", "uniform")]
    main3 = full_run.with_uniform_filled(main3, uniform_is_true)
    analysis = [r for r in main3 if r["problem_id"] in sets["analysis"]]
    out = {"task15_rerun": full_run.analyse(model_key, analysis, stim_by_id)}

    # Per-problem P(tested option), averaged over orders, for every condition including hedged.
    p = {}
    for r in full_run.with_uniform_filled([r for r in records if r["dataset"] == "c13k"], uniform_is_true):
        p.setdefault((r["problem_id"], r["condition"]), []).append(p_tested(r))
    avg = {k: np.mean(v) for k, v in p.items() if len(v) == 2}
    ids = sorted(i for i in sets["analysis"] if all((i, c) in avg for c in ("ambiguous", "uniform", "hedged", "true")))
    g = lambda a, b: [avg[(i, a)] - avg[(i, b)] for i in ids]
    out["hedged_twin"] = {
        "hedged_minus_uniform": summary(g("hedged", "uniform")),
        "ambiguous_minus_hedged": summary(g("ambiguous", "hedged")),
        "ambiguous_minus_uniform": summary(g("ambiguous", "uniform")),
    }

    # Agreement with the hosted run on the same questions.
    api_name = MODELS[model_key].get("api_name")
    local = {(r["problem_id"], r["condition"], "swapped" if r["swapped"] else "original"): p_tested(r) for r in analysis}
    pairs = []
    with (ROOT / "results" / "full_answers.csv").open(encoding="utf-8-sig") as f:
        # Models added after the hosted run have no api_name and skip this comparison.
        for row in (csv.DictReader(f) if api_name else []):
            v = row.get(f"{api_name}_p_tested_option")
            key = (int(row["problem_id"]), row["version"], row["order"])
            if v not in (None, "") and key in local:
                pairs.append((float(v), local[key]))
    if pairs:
        api, loc = np.array(pairs).T
        out["agreement_with_hosted_run"] = {
            "questions": len(pairs),
            "pearson_p": round(float(np.corrcoef(api, loc)[0, 1]), 4),
            "mean_abs_diff_p": round(float(np.abs(api - loc).mean()), 4),
            "same_choice_share": round(float(((api > 0.5) == (loc > 0.5)).mean()), 4),
        }

    # CPC18 (40 games), same gaps.
    cp = {}
    cpc_uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "cpc18" and r["source_amb"] and r["uniform_equals_true"]}
    for r in records:
        if r["dataset"] == "cpc18":
            conds = [r["condition"]] + (["uniform"] if r["condition"] == "true" and r["problem_id"] in cpc_uniform_is_true else [])
            for c in conds:
                cp.setdefault((r["problem_id"], c), []).append(p_tested(r))
    cids = sorted({k[0] for k in cp if all(len(cp.get((k[0], c), [])) == 2 for c in ("ambiguous", "true", "uniform"))})
    if cids:
        m = lambda c: np.array([np.mean(cp[(i, c)]) for i in cids])
        out["cpc18"] = {"ambiguous_minus_uniform": summary(m("ambiguous") - m("uniform")),
                        "ambiguous_minus_true": summary(m("ambiguous") - m("true"))}

    # Synthetic Ellsberg set: P(choosing the option whose composition is fully known).
    ells = {r["stim_id"]: r for r in read_jsonl(ROOT / "probes" / "ellsberg_set.jsonl")}
    cells = {}
    for r in records:
        if r["dataset"] != "ellsberg":
            continue
        e = ells[r["stim_id"]]
        a, b = (lp for _, lp in r["top_logprobs"])
        p_label_a = 1 / (1 + np.exp(b - a))
        uncertain_label = e["uncertain_option"] if not r["swapped"] else {"A": "B", "B": "A"}[e["uncertain_option"]]
        p_known = 1 - p_label_a if uncertain_label == "A" else p_label_a
        cells.setdefault((e["design"], e["frame"], e["version"]), []).append(p_known)
    out["ellsberg_p_known_option"] = {"|".join(k): summary(v) for k, v in sorted(cells.items())}

    # Token-length balance (task 12) and answer-format compliance.
    tokens = {}
    for r in records:
        if r["dataset"] == "c13k" and r["problem_id"] in sets["analysis"] and not r["swapped"]:
            tokens.setdefault(r["condition"], {})[r["problem_id"]] = r["prompt_tokens"]
    tdiff = lambda a, b: [tokens[a][i] - tokens[b][i] for i in tokens[a] if i in tokens[b]]
    out["token_balance"] = {
        "mean_tokens": {c: round(float(np.mean(list(v.values()))), 1) for c, v in tokens.items()},
        "ambiguous_minus_uniform": summary(tdiff("ambiguous", "uniform")),
        "hedged_minus_uniform": summary(tdiff("hedged", "uniform")),
    }
    mass = np.array([np.exp(r["top_logprobs"][0][1]) + np.exp(r["top_logprobs"][1][1]) for r in records])
    top_is_ab = np.array([r["top1_token"].strip() in ("A", "B") for r in records])
    out["format"] = {"answer_mass_mean": round(float(mass.mean()), 4), "answer_mass_min": round(float(mass.min()), 4),
                     "top_token_is_A_or_B": round(float(top_is_ab.mean()), 4)}
    return out, avg


# ---------------------------------------------------------------- activations

def build_rows(index, rows, sets):
    """Row numbers in the cache for each (problem, condition, swapped) of the analysis set."""
    uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    stim = {r["stim_id"]: r for r in rows}
    pos = {}
    for i, e in enumerate(index):
        parts = e["stim_id"].split("-")
        if parts[0] != "c13k":
            continue
        pid, cond = int(parts[1]), parts[2]
        if pid not in sets["analysis"]:
            continue
        pos[(pid, cond, e["swapped"])] = i
        if cond == "true" and pid in uniform_is_true:
            pos[(pid, "uniform", e["swapped"])] = i
    ids = sorted({k[0] for k in pos})
    conds = ("ambiguous", "uniform", "true", "hedged")
    ids = [i for i in ids if all((i, c, s) in pos for c in conds for s in (False, True))]
    # Stated probability of B's better outcome in the true twin (two-outcome B only).
    p_high = {i: stim[f"c13k-{i}-true"]["B_true"][0][1] for i in ids if stim[f"c13k-{i}-true"]["n_outcomes_B"] == 2}
    return ids, pos, p_high


def auc_paired(s_amb, s_uni):
    y = np.r_[np.ones(len(s_amb)), np.zeros(len(s_uni))]
    return roc_auc_score(y, np.r_[s_amb, s_uni]), float((s_amb > s_uni).mean())


def analyse_state(layer, X, ids, pos, p_high, folds, logit_gap, tok_uni, ells_X=None, ells_meta=None, probe=False):
    """All activation analyses at one residual state. X: dict (pid, cond, swapped) -> vector."""
    get = lambda pids, c: np.stack([X[(i, c, s)] for i in pids for s in (False, True)])
    res = {"state": layer, "dom_auc": [], "dom_paired_acc": [], "dom_auc_len": [], "cos_len": [], "dom_control_auc": [], "hedged_share": [],
           "probe_auc": [], "probe_control_auc": [], "h3b": {c: [] for c in ("ambiguous", "uniform", "hedged", "true")},
           "h3b_r2_true": [], "link": []}
    proj_gap_all, logit_gap_all = [], []
    for k in range(N_FOLDS):
        test = [i for i in ids if folds[i] == k]
        train = [i for i in ids if folds[i] != k]
        A_tr, U_tr = get(train, "ambiguous"), get(train, "uniform")
        d = A_tr.mean(0) - U_tr.mean(0)
        d /= np.linalg.norm(d) + 1e-12
        A_te, U_te, H_te = get(test, "ambiguous") @ d, get(test, "uniform") @ d, get(test, "hedged") @ d
        auc, acc = auc_paired(A_te, U_te)
        res["dom_auc"].append(auc)
        # Length control. Ambiguous prompts are always 5-46 tokens shorter than their uniform
        # twins, so no length-matched pairs exist. Instead: a length direction from how the
        # uniform prompts' activations vary with their own token count, its cosine with d, and
        # the held-out AUC once it is projected out of d.
        n_tok = np.repeat([tok_uni[i] for i in train], 2).astype(float)
        L = ((U_tr - U_tr.mean(0)) * (n_tok - n_tok.mean())[:, None]).mean(0)
        L /= np.linalg.norm(L) + 1e-12
        res["cos_len"].append(float(d @ L))
        d_perp = d - (d @ L) * L
        d_perp /= np.linalg.norm(d_perp) + 1e-12
        res["dom_auc_len"].append(auc_paired(get(test, "ambiguous") @ d_perp, get(test, "uniform") @ d_perp)[0])
        res["dom_paired_acc"].append(acc)
        res["hedged_share"].append(float((H_te - U_te).mean() / ((A_te - U_te).mean() + 1e-12)))
        # Control: swap the two labels within a random half of the training problems.
        flip = rng.random(len(train)) < 0.5
        flip2 = np.repeat(flip, 2)[:, None]
        Ac, Uc = np.where(flip2, U_tr, A_tr), np.where(flip2, A_tr, U_tr)
        dc = Ac.mean(0) - Uc.mean(0)
        dc /= np.linalg.norm(dc) + 1e-12
        res["dom_control_auc"].append(auc_paired(get(test, "ambiguous") @ dc, get(test, "uniform") @ dc)[0])
        # Projection gap vs behavioral gap, per held-out problem (orders averaged).
        pg = (A_te - U_te).reshape(-1, 2).mean(1)
        proj_gap_all += list(pg)
        logit_gap_all += [logit_gap[i] for i in test]

        if probe:
            mu, sd = A_tr.mean(0) / 2 + U_tr.mean(0) / 2, np.r_[A_tr, U_tr].std(0) + 1e-6
            Xtr = (np.r_[A_tr, U_tr] - mu) / sd
            ytr = np.r_[np.ones(len(A_tr)), np.zeros(len(U_tr))]
            Xte = (np.r_[get(test, "ambiguous"), get(test, "uniform")] - mu) / sd
            yte = np.r_[np.ones(2 * len(test)), np.zeros(2 * len(test))]
            clf = LogisticRegression(C=0.01, max_iter=300).fit(Xtr, ytr)
            res["probe_auc"].append(roc_auc_score(yte, clf.decision_function(Xte)))
            yc = np.r_[np.where(np.repeat(flip, 2), 0, 1), np.where(np.repeat(flip, 2), 1, 0)]
            clf = LogisticRegression(C=0.01, max_iter=300).fit(Xtr, yc)
            res["probe_control_auc"].append(roc_auc_score(yte, clf.decision_function(Xte)))

        # H3B: stated-probability probe trained on true twins, read out elsewhere.
        tr2 = [i for i in train if i in p_high]
        te2 = [i for i in test if i in p_high]
        T_tr = get(tr2, "true")
        mu, sd = T_tr.mean(0), T_tr.std(0) + 1e-6
        reg = RidgeCV(alphas=np.logspace(1, 6, 11)).fit((T_tr - mu) / sd, np.repeat([p_high[i] for i in tr2], 2))
        for c in res["h3b"]:
            pred = reg.predict((get(te2, c) - mu) / sd).reshape(-1, 2).mean(1)
            res["h3b"][c] += list(pred)
        y_true = np.array([p_high[i] for i in te2])
        pred_true = np.array(res["h3b"]["true"][-len(te2):])
        res["h3b_r2_true"].append(1 - ((pred_true - y_true) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum())

    out = {
        "state": layer,
        "dom_auc": round(float(np.mean(res["dom_auc"])), 4),
        "dom_paired_acc": round(float(np.mean(res["dom_paired_acc"])), 4),
        "dom_auc_length_removed": round(float(np.mean(res["dom_auc_len"])), 4),
        "cos_direction_length": round(float(np.mean(res["cos_len"])), 4),
        "dom_control_auc": round(float(np.mean(res["dom_control_auc"])), 4),
        "h3d_hedged_share": round(float(np.mean(res["hedged_share"])), 4),
        "h3b_r2_on_true": round(float(np.mean(res["h3b_r2_true"])), 4),
        "link_spearman_projgap_logitgap": round(float(stats.spearmanr(proj_gap_all, logit_gap_all).statistic), 4),
    }
    for c, v in res["h3b"].items():
        v = np.array(v)
        out[f"h3b_readout_{c}_mean"] = round(float(v.mean()), 4)
        out[f"h3b_readout_{c}_sd"] = round(float(v.std(ddof=1)), 4)
    amb = np.array(res["h3b"]["ambiguous"])
    out["h3b_readout_ambiguous_ci90"] = [round(float(x), 4) for x in np.percentile(
        [amb[rng.integers(0, len(amb), len(amb))].mean() for _ in range(1000)], [5, 95])]
    if probe:
        out["probe_auc"] = round(float(np.mean(res["probe_auc"])), 4)
        out["probe_control_auc"] = round(float(np.mean(res["probe_control_auc"])), 4)

    # H3D on the synthetic Ellsberg set, with a direction fitted on all analysis problems.
    if ells_X is not None:
        d = get(ids, "ambiguous").mean(0) - get(ids, "uniform").mean(0)
        d /= np.linalg.norm(d) + 1e-12
        s = ells_X @ d
        fam = {}
        for (family, version), v in zip(ells_meta, s):
            fam.setdefault(family, {}).setdefault(version, []).append(v)
        full = [f for f in fam.values() if all(k in f for k in ("unknown", "hedged", "known"))]
        un = np.array([np.mean(f["unknown"]) - np.mean(f["known"]) for f in full])
        he = np.array([np.mean(f["hedged"]) - np.mean(f["known"]) for f in full])
        out["ellsberg_unknown_minus_known"] = round(float(un.mean()), 4)
        out["ellsberg_hedged_minus_known"] = round(float(he.mean()), 4)
        out["ellsberg_hedged_share"] = round(float(he.mean() / (un.mean() + 1e-12)), 4)
        out["ellsberg_unknown_minus_known_sd_units"] = round(float(un.mean() / (s.std() + 1e-12)), 4)
    return out


def activations(out_dir, rows, sets, avg_p, records):
    acts, index = open_acts(out_dir)
    ids, pos, p_high = build_rows(index, rows, sets)
    order = rng.permutation(len(ids))
    folds = {ids[j]: int(k % N_FOLDS) for k, j in enumerate(order)}
    lg = {}
    for r in records:
        if r["dataset"] == "c13k" and r["problem_id"] in set(ids):
            lg.setdefault((r["problem_id"], r["condition"]), []).append(logit_tested(r))
    uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    logit_gap = {i: np.mean(lg[(i, "ambiguous")]) - np.mean(lg[(i, "true" if i in uniform_is_true else "uniform")]) for i in ids}
    toks = {(r["problem_id"], r["condition"]): r["prompt_tokens"] for r in records if r["dataset"] == "c13k" and not r["swapped"]}
    tok_uni = {i: toks[(i, "true" if i in uniform_is_true else "uniform")] for i in ids}
    ells_rows = [(k, e) for k, e in enumerate(index) if e["stim_id"].startswith("ells-")]
    ells_items = {r["stim_id"]: r for r in read_jsonl(ROOT / "probes" / "ellsberg_set.jsonl")}
    ells_meta = [(ells_items[e["stim_id"]]["family"], ells_items[e["stim_id"]]["version"]) for _, e in ells_rows]
    keys = sorted(pos)
    rows_needed = np.array([pos[k] for k in keys])
    n_states = acts.shape[0]
    print(f"{len(ids)} analysis problems ({len(p_high)} with two-outcome B), {n_states} states", flush=True)

    def one(layer):
        block = bf16_to_f32(acts[layer][rows_needed])
        X = dict(zip(keys, block))
        EX = bf16_to_f32(acts[layer][[k for k, _ in ells_rows]]) if ells_rows else None
        return analyse_state(layer, X, ids, pos, p_high, folds, logit_gap, tok_uni, EX, ells_meta, probe=(layer % PROBE_EVERY == 0))

    results = Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), verbose=5)(delayed(one)(layer) for layer in range(n_states))
    return {"problems": len(ids), "two_outcome_problems": len(p_high), "folds": N_FOLDS, "per_state": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--out", help="run directory (default outputs/<model>)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else output_dir(args.model)
    rows = read_jsonl(STIMULI)
    sets = problem_sets(rows)
    records = read_jsonl(out_dir / "records.jsonl")
    beh, avg_p = behavior(args.model, records, rows, sets)
    print(json.dumps({k: beh[k] for k in ("hedged_twin", "agreement_with_hosted_run", "format") if k in beh}, indent=2), flush=True)
    act = activations(out_dir, rows, sets, avg_p, records)
    out = {"model": args.model, "meta": json.loads((out_dir / "acts_meta.json").read_text()), "behavior": beh, "activations": act}
    (out_dir / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    cols = sorted({k for r in act["per_state"] for k in r if not isinstance(r[k], list)}, key=lambda c: (c != "state", c))
    with (out_dir / "layers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(act["per_state"])
    print(f"written to {out_dir / 'analysis.json'} and layers.csv", flush=True)


if __name__ == "__main__":
    main()
