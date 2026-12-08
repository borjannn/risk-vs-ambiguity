# Pre-registration: risk vs. ambiguity in LLMs

**Status: FROZEN on 2026-12-08** by the git tag `prereg-v1` on the commit that contains this line, before any activation result existed (both job 1 attempts so far, 4235 and 4236, crashed while loading the model and produced no output). `scripts/causal.py` (job 2, the first causal test) refuses to run until that tag exists. Changes after the freeze go in a dated amendment section at the end, and never edit the rules above it.

## What had been seen before the freeze

- **Seen:** task 15's behavioral results from the hosted API (`results/task15_behavioral_baseline.md`) on the 1,961-problem analysis set and the 100 pilot problems. Both models choose the unknown option about 18 points less often than its uniform twin. Behavioral H3B, the prediction that the ambiguous choice equals the uniform-twin choice, is therefore **already known to fail** and is not pre-registered as a test.
- **Not seen:** any activation, probe, direction, ablation or steering result. No local run, any behavior on the hedged twins or the synthetic Ellsberg set (task 13 was committed in `a8ac371` before any model saw it), and any analysis of the 452 human-comparison problems.

## Models and data

- **Models:** `Qwen/Qwen3.8-27B` (primary) and `google/gemma-4-31B-it` (replication), in bf16, with the prompt `v2_chat` (chat template, open assistant turn "Answer:", thinking off). Confirmatory decisions are made on **Qwen**. A claim is called general only if Gemma's estimate has the same sign.
- **Problems:** the 2,513 choices13k ambiguous problems.
  - **Analysis set (1,961):** all mechanistic tests.
  - **Pilot (100):** excluded from everything confirmatory.
  - **Human-comparison set (452):** used only for H3C and the human comparison (task 16), and only once both are registered as an amendment (both are open questions below).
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
| **H3C** | Direction strength relates to the human ambiguity effect | **Not pre-registered yet**: an open design problem, see "Open question: H3C" below | — |
| **H3D** | The direction encodes unknown probability, not hedged wording | At the H3A layer, on held-out problems: hedged share = mean(hedged − uniform projection) / mean(ambiguous − uniform projection) | hedged share ≤ 0.5 (the plan's "at least 2×" rule). Not 0: "about 50%" is itself a mildly imprecise probability, so a genuine ambiguity representation may move a little on it; a share near 1 would mean a hedging or vagueness feature. Reported on the synthetic Ellsberg set too (unknown vs. hedged vs. known), as a secondary out-of-distribution check with no decision attached |

**How the outcomes are read.** H3A and H3B are not mutually exclusive here, because the behavioral data already show aversion beyond a uniform prior. Four combinations are possible:
- **"Prior plus aversion":** H3B's readout is ≈ 0.5 *and* a causal direction carries the extra avoidance (H3A).
- **"Pure distinct category":** H3A passes and the readout is not ≈ 0.5.
- **"Uniform prior with a non-linear or distributed aversion":** H3B passes and H3A(b) fails.
- **"Neither":** report it as such, together with the power statement.

## Open question: the human target (task 4, to be decided with our supervisor, then added as an amendment)

Until this is decided, the model–human comparison (task 16) is **not** pre-registered. The 452 human-comparison problems stay unanalysed.

**What we know.** In-dataset estimates of human ambiguity attitude beyond a uniform (50%) prior, from task 2:

| Benchmark | Human attitude beyond the prior | Unit |
|---|---|---|
| choices13k, 452 no-feedback problems (online participants) | **+1.1 pt** [0.2, 2.7]: about none, slight seeking | choice-rate points |
| CPC18, 40 games (lab participants) | **−7.1 pt** [−10.8, −0.4]: clear aversion | choice-rate points |
| Classic urn experiments (Chew, Ratchford & Sagi 2013, Table 1, via Voorhoeve et al. 2016, fn. 6) | 27% (single-urn) to 66% (two-urn) averse **responses** | share of responses |

The models show about −18 pt against their uniform twins (task 15, hosted run).

**Why the obvious choice doesn't work:**
1. **A test with a known answer.** Comparing the model with choices13k's +1.1 pt alone is certain to "find" a difference, given −18 pt, so it adds no evidence.
2. **The benchmarks disagree.** Choosing the one benchmark where humans show no aversion makes the models look as un-human as possible. A reviewer would read that as cherry-picking.
3. **Humans and models are measured differently.** The model's gap comes from asking it both the ambiguous version and the uniform twin. Humans only saw the ambiguous version, so their "uniform" answer is a prediction of the task 2 baseline model, and its error enters the human estimate.
4. **The urn figures are in a different unit** (shares of responses, not a choice-rate gap) and come from designs our main data don't use.

**Candidate designs:**

| | Design | Strength | Weakness |
|---|---|---|---|
| a | Compare with **both** in-dataset benchmarks, each on its own problems (CPC18 games are in job 1). "More averse than humans" only if the model is more negative on both, with non-overlapping 95% CIs. Add a **parity check**: also measure the model the human way (train the same baseline on its own risky-version choices, predict its uniform answers) and see whether that matches the direct measurement. | Can fail (CPC18 at −7 pt is a real bar); addresses points 1–3 | Extra analysis code; CPC18 has only 40 games |
| b | As (a), without the parity check | Simpler | Leaves point 3 open |
| c | One benchmark, chosen and justified on theoretical grounds (e.g. CPC18 because it is the only *designed* ambiguity condition) | Simple, one number | Needs a justification that survives review; ignores the disagreement |
| d | Literature urn shares as the target, compared on the synthetic Ellsberg set | Matches the original plan and the classic paradigm | Different unit; the Ellsberg items aren't validated on humans |

**Questions for the supervisor.** Is "the human target" one number, or a range we report? Is a human measure that depends on a baseline model acceptable? Should H3C (above) and the human target be decided together, since H3C needs a target too?

## Fixed analysis choices

- **Layers:** every residual state is reported, so no single layer is cherry-picked. Per-layer tests in the sweeps are FDR-corrected (Benjamini–Hochberg, q = .05), and the uncorrected sweep is shown too. The confirmatory tests use one layer chosen by the rules above, so they need no correction.
- **Steering:** α ∈ {−2, −1, −0.5, 0.5, 1, 2} × the fit-split projection gap, at the H3A layer. Results on the choices13k confirm split (in distribution) and the Ellsberg set (out of distribution) are reported **separately**. Steering has no decision rule; it is a dose-response description.
- **Capability checks under every intervention:** A+B probability mass and the share of `true` twins on which the higher-EV option is chosen. An intervention that lowers the mass below 0.9 or the higher-EV share by more than 10 points is flagged as non-surgical, and its closure is not counted as support for H3A.
- **Shuffled-label control (Hewitt & Liang):** labels are swapped within a random half of the training problems. The real AUC must exceed the control AUC; the control should be about 0.5.
- **Logistic probe:** reported at every 4th state as an independent second read. No decision attached.

## Open question: H3C (to be decided with our supervisor, then added as an amendment)

**The hypothesis as planned.** "The strength of the ambiguity direction predicts how closely the model matches the size of the human ambiguity-aversion effect", tested by correlating direction strength with the distance from the human target *across layers and models*.

**Why it can't be tested as written:**
1. **Too few independent data points.** Two models × about 60 layers looks like 120 points, but neighbouring layers are almost copies of each other. The effective sample is a handful of points, and a correlation on that is not a test (task 2).
2. **No single human target.** The human effect depends on the design and the population: choices13k humans show about **0** aversion beyond a uniform prior (+1.1 pt), CPC18 humans **−7 pt**, and classic urn studies **27–66%** averse responses (single-urn vs. two-urn). The answer to "how close to humans" changes with the choice.
3. **"Direction strength" is undefined.** Candidates are the projection gap, the AUC, the norm of the diff-of-means vector, and the closure under ablation. They need not agree.

**Candidate reformulations:**

| | Test | Claim it supports | Main cost or weakness |
|---|---|---|---|
| A. Item level | Across the 452 human-comparison problems: Spearman correlation between each problem's projection gap and the human per-problem residual (no-feedback rate minus the task 2 uniform-prior prediction). Powered: MDE r ≈ 0.19. | "The direction tracks *which* problems humans treat as ambiguous" | The human residual depends on the task 2 baseline model, and per-problem human rates are noisy. It is not the original "size of the effect" claim. |
| B. Across models | Run 8–10 open models. Each gives one point: direction strength vs. |model gap − human gap|. | Closest to the original wording | Compute (several more GPU jobs), and n ≈ 10 is still small. |
| C. Causal dose-response | Steer with graded α (already in job 2) and ask whether the behavioral gap moves monotonically toward or away from the human value | "The direction controls the *size* of the aversion" | Shows control, not natural correspondence. Depends on the human target (point 2). |
| D. Drop it | Report H3C as exploratory only | — | Loses a planned hypothesis. |

**Questions for the supervisor.** Which claim should H3C support: item-level correspondence (A), cross-model correspondence (B) or causal control (C)? Is a human measure that depends on a baseline model acceptable? Which human benchmark, or a range?

**Constraint.** Whatever is chosen must be added as a dated amendment **before** the 452 human-comparison problems' activations are analysed. Job 1 caches them, but `scripts/analyse_activations.py` never reads them.

## Known limitations, stated in advance

- **Token length:** ambiguous prompts are shorter, and the length direction is projected out, not matched.
- **Prompt template:** only one is used, and the label bias (Gemma) is handled by averaging the orders.
- **The word "unknown":** this is what the hedged twin tests (H3D) and only partly.
- **Behavior-to-neural alignment** (Zhu, Yan & Griffiths) is not run before this freeze. When it is run, it is exploratory.
