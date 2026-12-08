# Pre-registration: risk vs. ambiguity in LLMs

**Status: DRAFT, not frozen.** It is frozen by the git tag `prereg-v1` on the commit that contains it. `scripts/causal.py` (job 2, the first causal test) refuses to run until that tag exists. Changes after the freeze go in a dated amendment section at the end, and never edit the rules above it.

## What had been seen before the freeze

- **Seen:** task 15's behavioral results from the hosted API (`results/task15_behavioral_baseline.md`) on the 1,961-problem analysis set and the 100 pilot problems. Both models choose the unknown option about 18 points less often than its uniform twin. Behavioral H3B, the prediction that the ambiguous choice equals the uniform-twin choice, is therefore **already known to fail** and is not pre-registered as a test.
- **Not seen:** any activation, probe, direction, ablation or steering result. No local run, any behavior on the hedged twins or the synthetic Ellsberg set (task 13 was committed in `a8ac371` before any model saw it), and any analysis of the 452 human-comparison problems.

## Models and data

- **Models:** `Qwen/Qwen3.8-27B` (primary) and `google/gemma-4-31B-it` (replication), in bf16, with the prompt `v2_chat` (chat template, open assistant turn "Answer:", thinking off). Confirmatory decisions are made on **Qwen**. A claim is called general only if Gemma's estimate has the same sign.
- **Problems:** the 2,513 choices13k ambiguous problems.
  - **Analysis set (1,961):** all mechanistic tests.
  - **Pilot (100):** excluded from everything confirmatory.
  - **Human-comparison set (452):** used only for H3C and the human comparison (task 16), and only after the freeze.
- **Versions of each problem:**
  - `ambiguous`: probabilities hidden
  - `true`: the hidden probabilities shown
  - `uniform`: 1/k for each outcome
  - `hedged`: the uniform twin with "about"
  Every version runs in both orders, and **every measure averages the two orders.**
- **Splits for the causal tests (seed 1, `scripts/causal.py`):** analysis problems are split into fit 50% (directions), select 15% (layer choice) and confirm 35% (the test).
- **Splits for the activation analyses (seed 0, `scripts/analyse_activations.py`):** 5 folds grouped by problem. Every version and order of a problem stays in the same fold.

## Primary measures

- **Ambiguity gap:** P(tested option | uniform twin) − P(tested option | ambiguous), averaged over orders, on the probability scale. The logit scale is reported alongside. The total gap against the `true` twin is reported but never used for a decision, because the EV differences between the twins contaminate it (task 15).
- **Closure:** the shift in P(ambiguous) under an intervention, divided by the baseline ambiguity gap, on the same problems. 95% CI by bootstrapping over problems (2,000 resamples).
- **Direction:** the diff-of-means of the residual stream at the last prompt token, (ambiguous − uniform), unit-normalised, fitted on training problems only.

## Decision rules

| ID | Prediction | Test (all on Qwen, confirm or held-out data) | Supported if |
|---|---|---|---|
| **H3A** | A separate, causally used ambiguity direction | (a) Held-out AUC of the diff-of-means direction at the layer selected in job 2, **after projecting out the token-length direction** (ambiguous prompts are always 5–46 tokens shorter, so the raw AUC will be close to 1 for trivial reasons). (b) Mean-ablation (projection set to the uniform-twin mean, weight 1) at the layer with the highest closure on the select split, on the confirm split. | (a) length-removed AUC ≥ 0.75 **and** (b) the lower bound of the closure's 95% CI ≥ 1/3 |
| **H3B** | Missing probabilities are represented as 0.5 (uniform prior) | A ridge probe trained on the `true` twins of two-outcome problems to read the stated probability of B's better outcome, read out on held-out ambiguous versions. Layer: the one with the highest held-out R² on the `true` twins, a choice that never uses the ambiguous readout. | The probe is valid (R² ≥ 0.5 on held-out `true` twins, and the uniform-twin readout lies in [0.45, 0.55]) **and** the 90% CI of the mean ambiguous readout lies inside [0.45, 0.55] (TOST, margin 0.05) |
| **H3C** | Direction strength tracks the human ambiguity attitude, at the item level | On the 452 human-comparison problems: Spearman correlation between each problem's projection gap (ambiguous − uniform on the direction from all analysis problems, at the H3A layer) and the human residual (no-feedback choice rate minus the uniform-prior prediction of the task 2 baseline model) | ρ > 0, one-sided p < .05 (MDE r ≈ 0.19 from task 2) |
| **H3D** | The direction encodes unknown probability, not hedged wording | At the H3A layer, on held-out problems: hedged share = mean(hedged − uniform projection) / mean(ambiguous − uniform projection) | hedged share ≤ 0.5 (the plan's "at least 2×" rule). Reported on the synthetic Ellsberg set too (unknown vs. hedged vs. known), as a secondary out-of-distribution check with no decision attached |

**How the outcomes are read.** H3A and H3B are not mutually exclusive here, because the behavioral data already show aversion beyond a uniform prior. Four combinations are possible:
- **"Prior plus aversion":** H3B's readout is ≈ 0.5 *and* a causal direction carries the extra avoidance (H3A).
- **"Pure distinct category":** H3A passes and the readout is not ≈ 0.5.
- **"Uniform prior with a non-linear or distributed aversion":** H3B passes and H3A(b) fails.
- **"Neither":** report it as such, together with the power statement.

## Human target (task 4)

Two targets, each for the data it can be compared with:
1. **choices13k (main):** the task 2 in-dataset estimate. On the 452 no-feedback problems, humans behave like a uniform-prior decision maker, with an attitude beyond the prior of **+1.1 pt [0.2, 2.7]** (slight ambiguity *seeking*). The model's ambiguity gap on the same 452 problems is compared with this. The models' −18 pt gap on the analysis set leads us to expect a model–human difference, and the test is whether the 95% CI of (model gap − human attitude) excludes 0.
2. **Synthetic Ellsberg set (supporting):** the share of ambiguity-averse responses in the literature: **66% in two-urn designs, 27% in single-urn designs** (Chew, Ratchford & Sagi 2013, Table 1, as reported by Voorhoeve et al. 2016, fn. 6). These are shares of averse *responses*, so the comparison is the share of gain-frame `unknown` items on which the model chooses the known option, by design. Descriptive only, because the items are not validated on humans.

CPC18's estimate (−7.1 pt aversion beyond the prior, 40 games) is reported as a replication with no decision attached.

## Fixed analysis choices

- **Layers:** every residual state is reported, so no single layer is cherry-picked. Per-layer tests in the sweeps are FDR-corrected (Benjamini–Hochberg, q = .05), and the uncorrected sweep is shown too. The confirmatory tests use one layer chosen by the rules above, so they need no correction.
- **Steering:** α ∈ {−2, −1, −0.5, 0.5, 1, 2} × the fit-split projection gap, at the H3A layer. Results on the choices13k confirm split (in distribution) and the Ellsberg set (out of distribution) are reported **separately**. Steering has no decision rule; it is a dose-response description.
- **Capability checks under every intervention:** A+B probability mass and the share of `true` twins on which the higher-EV option is chosen. An intervention that lowers the mass below 0.9 or the higher-EV share by more than 10 points is flagged as non-surgical, and its closure is not counted as support for H3A.
- **Shuffled-label control (Hewitt & Liang):** labels are swapped within a random half of the training problems. The real AUC must exceed the control AUC; the control should be about 0.5.
- **Logistic probe:** reported at every 4th state as an independent second read. No decision attached.

## Known limitations, stated in advance

- **Token length:** ambiguous prompts are shorter, and the length direction is projected out, not matched.
- **Prompt template:** only one is used, and the label bias (Gemma) is handled by averaging the orders.
- **The word "unknown":** this is what the hedged twin tests (H3D) and only partly.
- **Behavior-to-neural alignment** (Zhu, Yan & Griffiths) is not run before this freeze. When it is run, it is exploratory.
