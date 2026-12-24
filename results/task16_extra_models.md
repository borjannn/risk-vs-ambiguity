# Task 16: three further models (exploratory, after the freeze)

Run on 2026-12-14 on the FINKI A100s with the unchanged job 1 / job 2 pipeline (commit `c75cd13`). The models were added after `prereg-v1` and no addendum registered them, so everything here is **exploratory**. The pre-registered verdicts (Qwen3.8 decides, Gemma replicates) are unchanged.

- **Models (bf16):**
  - `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a1`: a third model family. No dense Llama near 30B exists; 8B fits on one GPU. Jobs 4508 / 4509.
  - `Qwen/Qwen3.5-9B` @ `c20223623576` and `Qwen/Qwen3.5-9B-Base` @ `68c46c4b3498`: the same model before and after instruction tuning. No base version of Qwen3.8-27B was published. Jobs 4478 / 4479 and 4480 / 4481.
- **Prompts:** identical to the main runs. Both Qwen3.5 models render every prompt to exactly the tokens Qwen3.8 sees. Llama's chat template adds its fixed default system header.
- **Splits:** the same seed and problem split as the main runs (confirm split: 687 problems). Candidate layers are every 4th (3, 7, …, 27 of 32).
- **Raw outputs:** `results/local/{llama,qwen35,qwen35base}/` (`analysis.json`, `layers.csv`, `causal.json`, `acts_meta.json`). There's no hosted run for these models, so no agreement check.

## Behavior

| | Qwen3.5-9B | Qwen3.5-9B-Base | Llama-3.1-8B |
|---|---|---|---|
| Ambiguity gap, ambiguous − uniform (1,961 problems) | **−18.3 pt** [−18.6, −18.1] | **−17.1 pt** [−17.5, −16.8] | **−13.5 pt** [−14.1, −12.9] |
| Hedged − uniform | −2.5 pt [−2.7, −2.4] | −1.5 pt [−1.7, −1.3] | +1.6 pt [1.4, 1.8] |
| CPC18, ambiguous − uniform (40 games) | −19.0 pt [−21.0, −17.0] | −17.5 pt [−20.9, −14.3] | −19.9 pt [−24.3, −15.6] |
| A+B probability mass | 0.87 | 0.88 | 0.99 |

- **All three avoid missing probabilities, and not vague ones,** like Qwen3.8 and Gemma.
- **The base model is nearly as averse as its instruct version** (−17.1 vs −18.3 pt). The aversion is present before instruction tuning.
- **The Qwen3.5 models put only 87–88% of their probability on A or B** (98–100% in the other models).

## Causal tests (confirm split, 687 held-out problems)

| | Qwen3.5-9B | Qwen3.5-9B-Base | Llama-3.1-8B |
|---|---|---|---|
| Selected layer (select split) | 19 / 32 (0.24; next best 0.10) | 19 / 32 (0.14; next 0.07) | 19 / 32 (0.16; layer 15: 0.16) |
| Mean ablation, w = 0.25 / 0.5 / 0.75 | 0.06 / 0.13 / 0.19 | 0.03 / 0.07 / 0.10 | 0.03 / 0.07 / 0.10 |
| **Mean ablation, w = 1** (rule: CI lower bound ≥ ⅓) | **0.24 [0.23, 0.25]**: below | **0.14 [0.13, 0.15]**: below | **0.14 [0.13, 0.15]**: below |
| Same, on log-odds | 0.30 | 0.20 | 0.33 |
| Zero ablation | 0.14 | 0.13 | −0.02 |
| Mean ablation, every layer | **1.05** [log-odds 1.05] | 0.39 [0.45] | 0.40 [−0.13] |
| Steering −2 / −1 / −0.5 | 0.39 / 0.24 / 0.14 | 0.29 / 0.14 / 0.07 | 0.27 / 0.13 / 0.07 |
| Steering +0.5 / +1 / +2 | −0.17 / −0.34 / −0.64 | −0.06 / −0.13 / −0.25 | −0.06 / −0.11 / −0.18 |
| Uniform twins moved by (w = 1) | +0.5 pt | 0.0 pt | +0.4 pt |
| Higher-EV share on `true`, before → after (w = 1) | 58.4 → 59.0% | 60.4 → 60.6% | 55.2 → 54.4% |
| A+B mass on ambiguous versions, before → after ablation (w = 1) | 0.90 → 0.87 | 0.89 → 0.88 | 0.99 |
| H3D hedged share at the selected layer (≤ 0.5) | 0.12 | 0.11 | 0.11 |
| ρ(projection gap, logit gap) at the selected layer | −0.38 | −0.23 | −0.63 |
| Ellsberg, known-option share on unknown urns, before → after | 0.68 → 0.65 | 0.65 → 0.64 | 0.65 → 0.64 |

- **None of the three meets the single-layer bar.** Closures are 0.14–0.24, against 0.61 in Qwen3.8 and 0.15 in Gemma. Four of the five models sit at 0.14–0.24, so **Qwen3.8 is the exceptional case.**
- **The direction is still causal and specific in every model.** The dose response is clean, steering moves aversion both ways, the uniform twins barely move, the higher-EV share holds, and hedging barely moves the direction (H3D shares about 0.11).
- **The best layer sits at the same relative depth:** 19 of 32 (59%) in all three, against 35 of 64 (55%) in Qwen3.8 and 39 of 60 (65%) in Gemma.
- **Instruction tuning concentrates the aversion in the direction (one pair, suggestive).** The base and instruct Qwen3.5 avoid ambiguity equally, but ablation closes 0.14 → 0.24 at one layer and 0.39 → 1.05 across all layers. In the instruct model, the direction carries all of the gap across layers; in the base model and in Llama, most of it lies elsewhere.
- **Capability rule caveat:** the Qwen3.5 models' A+B mass on ambiguous versions is about 0.9 *without* any intervention (0.898 and 0.893), so small drops decide the "mass ≥ 0.9" check. Full ablation lowers it to 0.868 and 0.882, so the check fails; steering with positive α raises it above 0.9. (Corrected 2026-12-23: this note used to say that the check can't be met and that ablation leaves the mass unchanged.) Since none of these closures counts as support anyway, this doesn't change any conclusion.
- **Llama's zero ablation does nothing (−0.02), while its mean ablation closes 0.14.** Setting the projection to zero is off-distribution for Llama.
- **Llama's closure on log-odds (0.33) is higher than on probabilities (0.14),** and ablating every layer goes negative on log-odds. Llama's effect is the least consistent across scales.
