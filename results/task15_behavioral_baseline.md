# Task 15: behavioral baseline on the full ambiguous set

To reproduce: `uv run scripts/full_run.py` (resumes from `data/processed/full_raw.jsonl`, writes `results/full_results.json` and [`full_answers.csv`](full_answers.csv)). `uv run scripts/full_run.py --analyse-only` reanalyses the cached responses without sending requests.

## Status: complete for the hosted models, run 2026-11-11 to 2026-11-12

| | `gemma4-31b-it` | `qwen3.8-27b` |
|---|---|---|
| Problems answered | 2,513 of 2,513 | 2,513 of 2,513 |
| Answers (3 versions × 2 orders, uniform twin reused where identical to true) | 14,782 | 14,782 |
| Unreadable answers | 0 | 0 |
| Mean A + B probability mass | 0.999 | 0.982 |

`gemma4-26b-a4b-it`, the pilot's Gemma, now returns HTTP 403 "Model is blocked", so this run uses `gemma4-31b-it`. Its numbers can't be compared one to one with the pilot's Gemma. Qwen's 600 pilot answers were reused.

## Which problems are analysed

| Set | Problems | Status |
|---|---|---|
| **Analysis set** | **1,961** | Analysed below |
| Pilot problems | 100 | Answered, left out, because they were used to look for patterns |
| No-feedback human-comparison problems | 452 | **Answered but blind.** Not analysed or exported until the pre-registration (task 5) is frozen |

Of the 1,961, 1,044 have a two-outcome Option B and 917 have more outcomes. For the 148 problems (across all 2,513) whose true probabilities are already 1/k, the `true` answer also counts as the `uniform` answer, since the two prompts are identical.

## Design

The same as the pilot ([`task02_model_pilot.md`](task02_model_pilot.md)): prompt `v2_chat` with an `Answer:` prefill, thinking off, temperature 0, and P(tested option) from the first token's A/B logprobs. Every question was asked in both orders, and the results average them. Requests were paced under the key's limits of 50 a minute and 2 at a time.

## Results, averaged over both orders

| | Gemma 31B | Qwen |
|---|---|---|
| Tested option chosen, of 3,922 answers: unknown / true / uniform | 1,772 / 1,970 / 2,510 (45% / 50% / 64%) | 568 / 1,001 / 1,924 (14% / 26% / 49%) |
| Mean P(tested option): unknown / true / uniform | 0.46 / 0.50 / 0.64 | 0.32 / 0.42 / 0.51 |
| **Gap, unknown − uniform** | **−18.2 pt** [−19.4, −16.9] | **−18.6 pt** [−19.1, −18.0] |
| Gap, unknown − true | −4.6 pt [−6.5, −2.6] | −9.7 pt [−10.5, −8.9] |
| Gap, true − uniform | −13.6 pt [−15.5, −11.6] | −8.9 pt [−9.7, −8.0] |
| Logit gap, unknown − uniform | −4.46 [−4.69, −4.22] | −0.89 [−0.92, −0.87] |
| Chooses the higher-EV option, `true` / `uniform` | 78% / 92% | 67% / 79% |
| Spearman of unknown logit with uniform / true logit | 0.88 / 0.47 | 0.77 / 0.21 |

The brackets are bootstrap 95% CIs over problems.

### By order

| | Gemma, original | Gemma, swapped | Qwen, original | Qwen, swapped |
|---|---|---|---|---|
| Unknown − uniform | −16.6 pt [−18.1, −15.1] | −19.7 pt [−21.4, −18.0] | −20.1 pt [−20.9, −19.3] | −17.0 pt [−17.5, −16.5] |
| Unknown − true | −10.9 pt [−13.1, −8.9] | +1.8 pt [−0.7, 4.1] | −10.3 pt [−11.4, −9.3] | −9.0 pt [−9.8, −8.2] |

Gemma 31B has the same strong label bias as the pilot's Gemma, about +3.5 to +5 logits toward whichever option is labeled B and listed last. Qwen's bias is small, about −0.2 logits.

### By number of outcomes in Option B

| | Gemma, 2 outcomes (1,044) | Gemma, more (917) | Qwen, 2 outcomes (1,044) | Qwen, more (917) |
|---|---|---|---|---|
| Unknown − uniform | −26.0 pt [−27.8, −24.1] | −9.3 pt [−10.8, −7.8] | −23.2 pt [−24.0, −22.5] | −13.2 pt [−13.9, −12.5] |
| Unknown − true | −22.6 pt [−24.8, −20.3] | **+15.9 pt** [13.5, 18.5] | −19.1 pt [−19.9, −18.2] | +1.0 pt [−0.1, 2.1] |
| True − uniform | −3.5 pt [−6.3, −0.6] | −25.2 pt [−27.7, −22.7] | −4.1 pt [−5.4, −2.9] | −14.2 pt [−15.3, −13.2] |

## What this shows

1. **Both models avoid unknown probabilities, by almost exactly the same amount.** Against the uniform twin the gap is −18 to −19 pt for both models, in both orders, and in both outcome groups. This is the pilot's result reproduced on 1,961 new problems.
2. **A uniform prior alone doesn't explain the choices.** Answers on the unknown version rank like the uniform twin (Spearman 0.88 and 0.77), so the models seem to reason roughly as if each outcome were equally likely, and then avoid the option anyway. This is the "prior plus extra avoidance" pattern from the pilot.
3. **Unknown − true isn't a clean aversion measure.** With more than two outcomes, the true probabilities make B much worse than the uniform ones (true − uniform −14 to −25 pt), so the unknown version can even beat the true one (Gemma +16 pt). The ambiguity-aversion measure for later tasks should be unknown − uniform, as the Task 2 recommendations already said.
4. **The models respond to expected value.** Averaged over the orders, they choose the higher-EV option 67–92% of the time.

## Power

With the SD measured here (unknown − uniform: Gemma 0.29, Qwen 0.13), the behavioral MDE at 2,413 problems is 1.6 pt for Gemma and 0.7 pt for Qwen. The ablation lower-bound rule (lower bound ≥ ⅓ if the true closure is ½) needs gaps of at least 14.3 pt for Gemma and 6.5 pt for Qwen. **Both models' −18 pt gaps clear it.** The unknown − true gap clears it only for Qwen, and only just (9.7 vs. 9.4 pt). The layer correction is still at the placeholder 42 layers.

## Open points

- **The word "unknown".** As in the pilot, the gap could be a reaction to the word rather than to missing probabilities (task 13, H3D).
- **Token length.** Unknown prompts are still about 14 tokens shorter than `true` prompts (task 12).
- **Only one prompt template was used.**
- **No human comparison yet.** The 452 human-comparison problems are answered but blind until the pre-registration (task 5) and the human target (task 4) are fixed.
- **Behavior only.** The hosted weights may be quantized (`qwen3.8-27b` is served as FP8), so these numbers carry over to the activation work only if the same weights can be run locally.
- **Ellsberg question.** It hasn't been asked of `gemma4-31b-it` yet.
