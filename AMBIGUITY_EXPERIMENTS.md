# Is it ambiguity? Wording, matching and graded tests

**Status: DRAFT, written 2026-12-24 for review. Only the dev split has been run (see the update below).** It becomes fixed when both of us agree and the commit is tagged `ambiguity-v1`; `scripts/slurm/job5.sbatch` refuses to run before that. It changes nothing in [`PREREGISTRATION.md`](PREREGISTRATION.md).

**What had been seen when this was written:** every result of tasks 14-29, and an exploratory check of the hosted answers on the 1,961 analysis problems (the gap grows with the spread of B's outcomes, and a pessimistic probability predicts choices better than a flat penalty). Job 3 and job 4 had finished on the cluster, but their results had not been read by the author of this file. Before the tag, Borjan should add what they had seen.

**Update, later on 2026-12-24, before the tag.** No rule, threshold or problem set was changed after any of this was seen:

- **Dev runs** (100 problems) finished on Qwen3.8 and Gemma. The author of this file has seen the answer mass and the pass or fail verdict of every rule, but not the estimates behind them. They are dev results, not findings.
- **Job 3** (human comparison and H3C) has been read for Qwen3.8 and Gemma, but not for the three smaller models.
- **Job 4** has been read for Qwen3.8 and Gemma: behavior-aligned direction, rank sweep, loss frames and distance test. The distance test bears on M: near the job 2 layer, the ambiguous versions lie closer to a low stated probability than to 50%, although only 4-8% of their shift lies along the probability axis.

Any change to the rules from here on must be listed here with its reason.

## Why

The main result rests on one phrase, "with probability unknown". Three questions are open:

1. Is the avoidance about missing probabilities, or about the word "unknown"? (**W**)
2. Do the models assume bad odds, dislike not knowing, or just react less to the odds? (**M**, replaces the H3B probe)
3. Does the direction follow *how much* is unknown? (**G**)

## Problems

- **Source:** choices13k problems that participants saw with stated probabilities (`source_amb = false`). The main runs only used the 2,513 ambiguous ones, so no model has been run on these.
- **Blinding:** the 452 human-comparison problems are never read. A problem is also dropped if its ambiguous prompt (same Option A, same B outcomes) equals that of any of the 2,513.
- **Filter:** B has two outcomes and A's EV lies strictly between them. Otherwise B's odds cannot matter. The gap may therefore be larger than on the original set, and the two are not compared directly.
- **Split (seed 5):** dev 100, fit 400, confirm 600. Dev is for checking prompts and may be run before the tag. Ablations use the first 300 confirm problems.
- Every prompt is run in both orders and averaged. The layer is the one job 2 selected for each model; nothing is re-selected.

## W. Wording

Each phrasing is compared with a twin in the same sentence frame that states 50%.

| Phrasing | Option B (outcomes 8 and -5) | Twin |
|---|---|---|
| `unknown` | 8 with probability unknown, -5 with probability unknown | `p50` |
| `undisclosed` | 8 with probability not disclosed, -5 with probability not disclosed | `p50` |
| `question` | 8 with probability ?, -5 with probability ? | `p50` |
| `outcomes` | 8 or -5 | 8 or -5, each with probability 50% |
| `chances` | 8 or -5, with chances that are not given | 8 or -5, with chances of 50% each |
| `some` | 8 with some probability, otherwise -5 | 8 with probability 50%, otherwise -5 |

- **Irrelevant unknown:** `p50` plus "ticket colour unknown", against `p50` plus "ticket colour blue".
- **Which side is unknown:** a 2 x 2 (A stated or unknown, B stated or unknown), on the confirm problems where A also has two outcomes. All stated odds are 50%.
- **Transfer:** mean ablation, as in job 2, with four kinds of direction: the phrasing's own; the average of the *other five*; the irrelevant-unknown direction; three random directions.

| ID | Prediction if it is ambiguity | Supported if |
|---|---|---|
| **W1** | Avoidance does not depend on the phrase | The gap's 95% CI is below 0 in at least 5 of 6 phrasings, and the median gap is at least half the `unknown` gap |
| **W2** | An irrelevant unknown does little | The 95% CI of the irrelevant gap lies within a quarter of the `unknown` gap, either side of 0 |
| **W3** | It is not specific to Option B | Hiding A's odds raises P(B): 95% CI above 0 |
| **W4** | One shared direction | In at least 5 of 6 phrasings, the other-five direction closes at least half of what the own direction closes, and its CI lies above that of every random direction. A phrasing with a gap under 3 points counts as a failure |

## M. Matching probabilities

The model chooses between a gamble with stated odds *p* and the same prizes on an urn. The *p* at which it is indifferent is its **matching probability**.

- Option A: "8 with probability p%, -5 with probability (100-p)%", for 13 values of p from 2 to 98.
- Option B: "8 if a ball drawn from an urn is red, otherwise -5; the urn holds 99 balls, red, black and yellow in an unknown mix".
- The winning event is each single colour and each pair of colours. 100 prize pairs come from the confirm problems.
- **Calibration:** the same with "33 red, 33 black and 33 yellow". The answers should be 1/3 and 2/3.

With the averages m_s (single colours) and m_c (pairs), following Baillon et al. (2018):

- **b = 1 - m_s - m_c**: aversion. Above 0 when both an event *and its complement* are underweighted.
- **a = 3 x (1/3 - (m_c - m_s))**: insensitivity. Above 0 when all odds are pulled towards the middle.

A uniform prior with no aversion gives a = b = 0. A single matching probability cannot separate these, which is why the complement is needed.

| ID | Question | Rule |
|---|---|---|
| **M0** | Is the method valid for this model? | Known urn: m_s within .05 of 1/3, m_c within .05 of 2/3, and at most 20% of crossings outside the 2-98% range. If it fails, M1 and M2 are not interpreted |
| **M1** | Aversion | 95% CI of b (unknown urn minus known urn) above 0 |
| **M2** | Insensitivity | 95% CI of a (unknown urn minus known urn) above 0 |

Reported without a rule: the matching probability of the main wording ("8 with probability unknown, ..."), and the share of non-monotonic answers.

## G. Graded ambiguity

"8 with probability between 40% and 60%, -5 with probability between 40% and 60%", with widths 2, 10, 20, 40, 60, 80 and 100 points around 50%. The sentence stays the same, so unlike "unknown" against "50%" there is almost no wording or length difference.

| ID | Prediction | Supported if |
|---|---|---|
| **G1** | The `unknown` direction follows the width | Spearman of width and mean projection at least .9, and the 95% CI of the mean per-problem slope above 0 |
| **G2** | Behavior follows the width | Spearman of width and mean P(B) at most -.9, and the 95% CI of the slope below 0 |

Reported without a rule: how far the 0-100% range gets towards `unknown`, and whether ablating the direction flattens the behavioral slope.

## Reading the outcomes

- **W1, W2 and G1 pass:** the claim "ambiguity direction" is justified for that model.
- **W1 fails, or W2 fails:** the paper has to say "response to the word *unknown*" or "response to missing information".
- **W1 passes, W4 fails:** the behavior is general, the direction is tied to the phrase.
- **G1 fails:** the direction marks "no number given", not the amount of ambiguity.
- **M0 fails:** the assumed probability stays unmeasured.

Decisions are made on Qwen3.8. Gemma must agree before a claim is called general, and the other three models are reported as they come out. All outcomes are reported, including failures. There are eight rules, so an isolated pass is weak evidence.

## Limits

- The problems are new, but the questions came from results we had already seen.
- "?" and "8 or -5" are odd ways to describe a gamble, and the model may read them as mistakes.
- The urn text is longer than the stated gamble, so M0 matters: it shows whether that alone shifts the choice.
- A width of 100 uses "0%" and "100%", which are special numbers. G is also reported without it.
- Thinking is off, as in the main runs.

## Files and how to run

| File | What it does |
|---|---|
| [`scripts/build_ambiguity_probes.py`](scripts/build_ambiguity_probes.py) | Builds the prompts (gitignored) and `results/ambiguity_probes_summary.json` with their SHA-256 |
| [`scripts/ambiguity_run.py`](scripts/ambiguity_run.py) | GPU run; saves the answers to every prompt |
| [`scripts/analyse_ambiguity.py`](scripts/analyse_ambiguity.py) | Applies the rules above, CPU only |
| [`scripts/test_ambiguity.py`](scripts/test_ambiguity.py) | Blinding, prompt and recovery tests, plus an optional tiny-model run |
| [`scripts/slurm/job5.sbatch`](scripts/slurm/job5.sbatch) | One model per job, generic job name |

It needs neither the activation caches nor any file from `outputs/`; the layer comes from the committed `results/local/<model>/causal.json`.

1. Review, then run dev on the cluster: `sbatch --export=ALL,MODEL=qwen,SPLIT=dev scripts/slurm/job5.sbatch`. Check only that the prompts work (answer mass, no crash).
2. Fix the text if needed, commit, and tag `ambiguity-v1`.
3. `sbatch --export=ALL,MODEL=qwen scripts/slurm/job5.sbatch`, then Gemma, then the others.
