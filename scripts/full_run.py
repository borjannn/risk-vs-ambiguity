"""Behavioral run on every choices13k ambiguous problem (2,513), the pilot design at full size.

Each problem is asked in the `ambiguous`, `true` and `uniform` conditions, in both orders, with
the same prompt (v2_chat) and answer reading as pilot.py. When a problem's true probabilities
are already uniform, its `uniform` prompt is identical to `true`, so it isn't sent again and the
`true` answer stands in for it. Answers the pilot already collected for the same model are reused.

Only the analysis set is analysed: the problems that are neither in the pilot nor among the 452
with no-feedback human rates. The 452 stay blind until the pre-registration (task 5) is frozen,
so their answers are collected and counted but not analysed or exported.

Reads FINKI_API_BASE_URL and FINKI_API_KEY from .env. Raw responses are cached in
data/processed/full_raw.jsonl, so an interrupted run resumes. Writes results/full_results.json
and results/full_answers.csv (analysis set only).
Usage: uv run scripts/full_run.py [max_problems]
       uv run scripts/full_run.py --analyse-only   (no requests; analyses the cached responses)
"""

import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pilot import PROMPT_VERSION, RAW as PILOT_RAW, ROOT, analyse_swap, ask, load_stimuli, read_answer, read_env, user_message

RAW = ROOT / "data" / "processed" / "full_raw.jsonl"
OUT = ROOT / "results" / "full_results.json"
CSV_OUT = ROOT / "results" / "full_answers.csv"
PILOT_RESULTS = ROOT / "results" / "pilot_results.json"

MODELS = ("gemma4-31b-it", "qwen3.8-27b")
CONDITIONS = ("ambiguous", "true", "uniform")
RATE_PER_MINUTE = 48  # the key allows 50 requests a minute
PARALLEL = 2  # and at most 2 at a time
MAX_CONSECUTIVE_FAILURES = 5


def record(model, stim, swapped, resp):
    choice = resp["choices"][0]
    items = (choice.get("logprobs") or {}).get("content") or []
    return {
        "model": model,
        "stim_id": stim["stim_id"],
        "problem_id": stim["problem_id"],
        "condition": stim["condition"],
        "repeat": 0,
        "swapped": swapped,
        "prompt_version": PROMPT_VERSION,
        "text": (choice.get("message") or {}).get("content"),
        "top_logprobs": [[t["token"], t["logprob"]] for t in items[0].get("top_logprobs", [])] if items else [],
        "prompt_tokens": (resp.get("usage") or {}).get("prompt_tokens"),
    }


def load_cached():
    """First-order answers from this run and from the pilot, one per (model, stimulus, order)."""
    out = {}
    for path in (PILOT_RAW, RAW):
        if path.exists():
            for line in path.open(encoding="utf-8"):
                r = json.loads(line)
                if r["model"] in MODELS and r["repeat"] == 0 and r["prompt_version"] == PROMPT_VERSION:
                    r["swapped"] = r.get("swapped", False)
                    out[(r["model"], r["stim_id"], r["swapped"])] = r
    return out


def run(stims, cached, rank):
    """Sends the missing requests, paced under the key's rate and parallel-request limits.

    Problems go in order of `rank` (analysis set first), and each problem's versions, orders
    and models are sent together, so a run stopped early leaves complete, balanced problems.
    """
    base, key = read_env()
    jobs = [
        (m, s, sw)
        for s in sorted(stims, key=lambda s: (rank(s["problem_id"]), s["problem_id"], CONDITIONS.index(s["condition"])))
        for sw in (False, True) for m in MODELS
        if (m, s["stim_id"], sw) not in cached
    ]
    print(f"{len(jobs)} requests to send, at least {len(jobs) / RATE_PER_MINUTE / 60:.1f} hours", flush=True)
    lock, slots = threading.Lock(), threading.Semaphore(PARALLEL)
    state = {"failures": 0, "done": 0, "stop": False}

    def work(f, model, stim, swapped):
        try:
            resp = ask(base, key, model, stim["prompt"], swapped)
            with lock:
                f.write(json.dumps(record(model, stim, swapped, resp)) + "\n")
                f.flush()
                state["failures"], state["done"] = 0, state["done"] + 1
                if state["done"] % 500 == 0:
                    print(f"{time.strftime('%H:%M')} {state['done']}/{len(jobs)}", flush=True)
        except RuntimeError as e:
            with lock:
                state["failures"] += 1
                print(f"FAILED {model} {stim['stim_id']}: {e}", flush=True)
                if state["failures"] >= MAX_CONSECUTIVE_FAILURES:
                    state["stop"] = True
        finally:
            slots.release()

    next_at = time.monotonic()
    with RAW.open("a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
        for model, stim, swapped in jobs:
            slots.acquire()
            if state["stop"]:
                break
            time.sleep(max(0.0, next_at - time.monotonic()))
            next_at = time.monotonic() + 60 / RATE_PER_MINUTE
            pool.submit(work, f, model, stim, swapped)
    if state["stop"]:
        print("too many consecutive failures, stopping; rerun to resume", flush=True)
    return not state["stop"]


def with_uniform_filled(records, uniform_is_true):
    """Adds the `true` answer as the `uniform` answer where the two prompts are identical."""
    extra = [{**r, "condition": "uniform"} for r in records if r["condition"] == "true" and r["problem_id"] in uniform_is_true]
    return records + extra


def analyse(model, records, stim_by_id):
    answers = [read_answer(r["top_logprobs"]) for r in records]
    readable = [a for a in answers if a]
    by_key = {(r["problem_id"], r["condition"], r["swapped"]): a for r, a in zip(records, answers) if a}
    ids = sorted({k[0] for k in by_key if all((k[0], c, s) in by_key for c in CONDITIONS for s in (False, True))})
    # The tested option is the original B: label B in the original order, label A when swapped.
    chose = {c: sum((by_key[(p, c, False)]["p_b"] > 0.5) + (by_key[(p, c, True)]["p_b"] < 0.5) for p in ids) for c in CONDITIONS}
    tokens = lambda c: np.array([r["prompt_tokens"] for r in records if r["condition"] == c and not r["swapped"] and r["problem_id"] in set(ids)])
    two = {p for p in ids if stim_by_id[f"c13k-{p}-true"]["n_outcomes_B"] == 2}
    return {
        "answers": len(records),
        "unreadable": len(answers) - len(readable),
        "answer_mass_mean": round(float(np.mean([a["mass"] for a in readable])), 4),
        "tested_option_chosen_of_both_orders": {c: {"chosen": int(chose[c]), "of": 2 * len(ids)} for c in CONDITIONS},
        "prompt_tokens_mean": {c: round(float(tokens(c).mean()), 1) for c in CONDITIONS} if ids else None,
        "all_problems": analyse_swap([r for r in records if r["problem_id"] in set(ids)], stim_by_id),
        "two_outcome_problems": analyse_swap([r for r in records if r["problem_id"] in two], stim_by_id),
        "more_outcome_problems": analyse_swap([r for r in records if r["problem_id"] in set(ids) - two], stim_by_id),
    }


def export(records_by_model, stim_by_id, analysis_ids):
    rows = {}
    for model, records in records_by_model.items():
        for r in records:
            if r["problem_id"] not in analysis_ids:
                continue
            swapped = r["swapped"]
            twin = stim_by_id[f"c13k-{r['problem_id']}-true"]
            stim = stim_by_id[r["stim_id"]]  # for a filled-in uniform answer this is the identical true prompt
            out = rows.setdefault((r["problem_id"], r["condition"], swapped), {
                "problem_id": r["problem_id"],
                "version": r["condition"],
                "order": "swapped" if swapped else "original",
                "tested_option_label": "A" if swapped else "B",
                "n_outcomes_B": twin["n_outcomes_B"],
                "ev_A": round(twin["ev_A"], 2),
                "ev_B_true": round(twin["ev_B_true"], 2),
                "ev_B_uniform": round(twin["ev_B_uniform"], 2),
                "question": user_message(stim["prompt"], swapped),
            })
            ans = read_answer(r["top_logprobs"])
            answer = (r["text"] or "").strip()
            out[f"{model}_answer"] = answer
            out[f"{model}_chose_tested_option"] = answer == out["tested_option_label"]
            out[f"{model}_p_tested_option"] = round(1 - ans["p_b"] if swapped else ans["p_b"], 4) if ans else ""
    table = sorted(rows.values(), key=lambda r: (r["problem_id"], CONDITIONS.index(r["version"]), r["order"]))
    columns = list(table[0])[:9] + [f"{m}_{f}" for m in MODELS for f in ("answer", "chose_tested_option", "p_tested_option")]
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(table)
    return len(table)


def main():
    rows = load_stimuli()
    stim_by_id = {r["stim_id"]: r for r in rows}
    args = sys.argv[1:]
    analyse_only = "--analyse-only" in args
    amb = sorted(r for r in {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"]})
    if args and not analyse_only:
        amb = amb[: int(args[0])]
    uniform_is_true = {r["problem_id"] for r in rows if r["dataset"] == "c13k" and r["source_amb"] and r["uniform_equals_true"]}
    picked = set(amb)
    stims = [
        r for r in rows
        if r["dataset"] == "c13k" and r["problem_id"] in picked and r["condition"] in CONDITIONS
        and not (r["condition"] == "uniform" and r["problem_id"] in uniform_is_true)
    ]
    pilot_ids = set(json.loads(PILOT_RESULTS.read_text())["problem_ids"])
    human_ids = {
        r["problem_id"] for r in rows
        if r["dataset"] == "c13k" and r["source_amb"] and r["human_condition"] and r["human"]["no_feedback"] is not None
    }
    analysis_ids = set(amb) - pilot_ids - human_ids
    rank = lambda p: 0 if p in analysis_ids else 1 if p in pilot_ids else 2
    finished = None if analyse_only else run(stims, load_cached(), rank)

    cached = load_cached()
    records_by_model = {
        m: with_uniform_filled([r for (model, _, _), r in cached.items() if model == m and r["problem_id"] in picked], uniform_is_true)
        for m in MODELS
    }
    out = {
        "last_run_finished": finished,
        "prompt_version": PROMPT_VERSION,
        "problems": {
            "requested": len(amb),
            "pilot": len(pilot_ids & picked),
            "human_comparison_blind": len(human_ids & picked),
            "analysis_set": len(analysis_ids),
            "uniform_twin_identical_to_true": len(uniform_is_true & picked),
        },
        "collected_per_model": {
            m: {
                "all": sum(1 for r in recs if r["condition"] != "uniform" or r["problem_id"] not in uniform_is_true),
                "human_comparison_blind": sum(1 for r in recs if r["problem_id"] in human_ids and (r["condition"] != "uniform" or r["problem_id"] not in uniform_is_true)),
            }
            for m, recs in records_by_model.items()
        },
        "analysis_set": {m: analyse(m, [r for r in recs if r["problem_id"] in analysis_ids], stim_by_id) for m, recs in records_by_model.items()},
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    n = export(records_by_model, stim_by_id, analysis_ids)
    print(json.dumps({k: out[k] for k in ("last_run_finished", "problems", "collected_per_model")}, indent=2))
    print(f"\nwritten to {OUT.relative_to(ROOT)} and {CSV_OUT.relative_to(ROOT)} ({n} questions)")


if __name__ == "__main__":
    main()
