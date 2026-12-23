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

---

# Amendments

## Amendment 1 (2026-12-20): the human target (task 4), design (a)

**DRAFT, not yet committed.** It counts as registered only once it is committed, and that commit must come before anything reads the 452 human-comparison problems. H3C is still open and is not covered here.

**What had been seen before this amendment.**
- **Seen:** every mechanistic result (tasks 14–29) and the CPC18 behavioral gaps of all five models: about −20 pt against the uniform twin (Qwen3.8 −21.6, Gemma −19.5, plus the three exploratory models). The CPC18 half of this comparison is therefore **not blind**, and it is labelled that way in the paper.
- **Not seen:** any model behavior or activation on the 452 choices13k human-comparison problems, in any version.

**Design (a): two benchmarks, each on its own problems, with a parity check.**

1. **Sign convention.** Attitude = P(choose the ambiguous option) − P(the same choice under a uniform prior), in choice-rate points, averaged over orders. Negative means aversion.
2. **Human attitude.** This is the task 2 estimate with the uniform-prior weight fixed at w = 1, so it matches the model's uniform twin. A gradient-boosted regressor (`scripts/power_analysis.py`, unchanged) is trained on the risky no-feedback problems and predicts each ambiguous problem's rate with B's probabilities set to 1/k. The attitude is the observed human rate minus that prediction. The values are already computed: choices13k (452) **+1.1 pt** [0.1, 2.1] and CPC18 (40) **−7.1 pt** [−11.1, −3.0]. The CIs bootstrap over problems.
3. **Model attitude (direct).** P(ambiguous) − P(uniform twin) on the same problems: the 452 for choices13k and the 40 games for CPC18. The 95% CI comes from a bootstrap over problems with 2,000 resamples.
4. **Decision rule** (confirmatory on Qwen3.8; Gemma must show the same sign before the claim is called general):
   - **"More averse than humans"**: on **both** benchmarks the model's attitude is below the human one and the two 95% CIs do not overlap.
   - **"Less averse than humans"**: the mirror image, on both benchmarks.
   - **"Human-like"**: on both benchmarks the 95% CI of (model − human) lies inside ±3 pt.
   - **Otherwise "mixed"**, reported with both differences and no headline claim.
5. **Parity check (choices13k only).** This measures the model the way humans are measured. The same regressor, with the same features and hyperparameters, is trained on the model's own choices on the `true` twins, out-of-fold with 5 folds grouped by problem. It then predicts the model's uniform-twin rate on the 452, and the indirect attitude is P(ambiguous) − prediction. **Parity holds** if the 95% CI of (indirect − direct) includes 0 **or** |indirect − direct| ≤ 2 pt. If parity fails, the choices13k comparison is repeated with the indirect measure, and a conclusion stands only if both versions give it. CPC18 gets no parity check because 40 `true` twins are too few to train the regressor, and this is reported as a limitation.
6. **Literature urn shares** (27% single-urn, 66% two-urn) are cited as context only. They use a different unit, so no test uses them.
7. **Exploratory models** (Llama-3.1-8B, Qwen3.5-9B base and instruct) are run through the same comparison and reported as exploratory.

## Amendment 2 (2026-12-20): H3C, reformulations A (confirmatory) and C (secondary)

**DRAFT, not yet committed.** Like Amendment 1, it must be committed before anything reads the 452 human-comparison problems. It uses the human measure fixed in Amendment 1.

**What had been seen before this amendment.** Everything listed under Amendment 1. In addition, the steering dose response on the choices13k confirm split: in Qwen, −2 / −1 / −0.5 × the gap closes 87 / 55 / 31% of it, and +0.5 / +1 / +2 widens it by 30 / 58 / 87%. In Gemma the response is weak. So a monotonic response is already known **in distribution**. For C, the new information is the 452 problems and whether the human value can be reached.

**Fixed for both tests.**
- **Direction and layer:** the job 2 diff-of-means direction, fitted on the fit split (seed 1), at the H3A layer job 2 selected: **35 for Qwen3.8 and 39 for Gemma.** Nothing is refitted on the 452.
- **Human per-problem residual (choices13k):** the observed no-feedback rate of choosing the ambiguous option minus the Amendment 1 regressor's prediction at w = 1, so a negative value means aversion. This is the per-problem version of the +1.1 pt in Amendment 1.
- **Confirmatory model:** Qwen3.8. Gemma must show the same sign before the claim is called general. The three exploratory models are reported as exploratory.

### H3C-A (confirmatory): item-level correspondence

**Claim:** the direction tracks *which* problems humans treat as more ambiguous. This is a narrower claim than the original "predicts the size of the effect".

- **Strength per problem:** the projection gap, projection(ambiguous) − projection(uniform twin) onto the direction, averaged over both orders, with the token-length direction projected out first (as in H3A).
- **Test:** the **partial Spearman** correlation, across the 452 problems, between the projection gap and the human residual, controlling for (i) the number of B's outcomes and (ii) the token-length difference between the ambiguous version and its uniform twin. Both drive prompt form and could drive both variables, so they are controlled for. The p-value comes from a one-sided permutation test (10,000 permutations of the human residual against the problems, applied to the rank residuals after the controls are partialled out).
- **Predicted sign: negative.** A larger ambiguity signal in the model goes with more human aversion.
- **Supported if:** partial ρ < 0 with one-sided p < .05 on Qwen3.8, and Gemma's ρ has the same sign.
- **Power and noise:** the minimum detectable effect is r ≈ 0.19 after correcting for human noise (task 2). The reliability of the human residual (task 2, `reliability_of_human_gap`) is reported, along with the noise-corrected ρ. The decision uses the **uncorrected** ρ.
- **Reported alongside, without a decision attached:**
  - (a) the raw Spearman, without the controls;
  - (b) the same test with the model's own behavioral per-problem gap, P(ambiguous) − P(uniform), in place of the projection gap;
  - (c) the partial ρ of the projection gap controlling for that behavioral gap as well. (c) asks whether the representation tells us more about humans than the model's choices already do.
- **"Not supported"** means the direction exists but does not track human item-level ambiguity. That outcome is reported as such.

### H3C-C (secondary): causal dose response toward the human value

**Claim:** the direction controls the *size* of the aversion, and moving along it can bring the model to the human level. This shows control, not natural correspondence, and the paper says so.

- **Run:** a new GPU job. The steering from job 2 (add α × the fit-split gap × the direction at the H3A layer) is applied on (i) the 452 human-comparison problems and (ii) the 40 CPC18 games. The steering directions are α ∈ {−2, −1.5, −1, −0.5, 0, +0.5, +1}, so there are more points on the side that closes the gap. The measures are the attitude (Amendment 1's sign convention) at each α, with a bootstrap 95% CI, and the capability checks from the frozen rules.
- **Monotonicity:** Spearman ρ between α and the attitude over the 7 points. It counts as monotonic if ρ ≥ 0.9.
- **Human value reached:** on each benchmark, either some **surgical** α (passes the frozen capability checks) gives an attitude whose 95% CI contains the human value, or the human value lies between the point estimates of two adjacent surgical α values. Humans are at +1.1 pt on choices13k and −7.1 pt on CPC18.
- **Reported as:** "monotonic and reaches the human value on both benchmarks", "monotonic, reaches it on one", "monotonic but cannot reach it surgically", or "not monotonic". C is secondary: it supports the paper's framing but cannot by itself make H3C "supported".
- **Exploratory extra:** the α at which the model matches humans, per benchmark, interpolated linearly. If the two α values differ, that is a direct measure of how much the two human populations differ in the model's own units.

## Amendment 3 (2026-12-20): clarifications to Amendments 1 and 2, made while writing the analysis code

Made before anything read the 452 human-comparison problems. It corrects one error and fixes details the earlier text left open. The tag `prereg-v2` marks the commit that contains it. `scripts/human_comparison.py`, `scripts/steer_human.py` and `scripts/slurm/job3.sbatch` refuse to run without it.

- **H3C-C, monotonicity (correction).** In job 2's convention, positive α *widens* the gap, so the attitude falls as α rises. Monotonic therefore means Spearman ρ(α, mean attitude) **≤ −0.9**. Amendment 2's "ρ ≥ 0.9" had the sign wrong.
- **H3C-C, reference answer.** The attitude at each α is P_α(ambiguous) − P_0(uniform twin), measured against the **unsteered** uniform answer, as in job 2's closure. P_α(ambiguous) − P_α(uniform) is reported without a decision attached.
- **H3C-C, capability checks.** These are computed per benchmark. "Surgical" means the A+B mass on the ambiguous version is ≥ 0.9 and the higher-EV share on the `true` twins (twins with equal EVs excluded) falls by at most 10 points against α = 0.
- **H3C-A, details.**
  - The length direction is computed as in `scripts/analyse_activations.py`. It is fitted on the fit-split uniform prompts at the same residual state as the direction (layer + 1).
  - The partial Spearman residualises the ranks of both variables on the ranks of the controls by OLS.
  - The permutation test permutes the residualised human ranks.
- **Amendment 1, parity regressor.** It is trained on the model's `true`-twin answers for all 2,513 choices13k ambiguous problems (5 folds over problems, seed 0), and each of the 452 is predicted by the fold that did not train on it.
- **Amendment 1, verdict order.** "More averse" and "less averse" (non-overlapping CIs) are checked before "human-like" (the ±3 pt band).
- **Human CIs** bootstrap over problems and leave out uncertainty in the task 2 baseline model (already stated in task 2).
- **Exploratory models** use the layer that their own job 2 selected.

## Note (2026-12-23): status of Amendments 1 and 2

The headers of Amendments 1 and 2 still read "DRAFT, not yet committed". Both were committed on 2026-12-20 in `9b74934`; Amendment 3 followed in `23539aa`, which carries the tag `prereg-v2`. All three are therefore registered. No model result on the 452 human-comparison problems had been read when this note was written. The note changes no rule.

**Two readings of the job 3 code, recorded before it ran (2026-12-23).** They come from a code review, and the code at `prereg-v2` is run unchanged.
- **H3C-C, "two adjacent surgical α values"** means neighbours among the α values that pass the capability checks. If a failed α lies between them, the pair still counts, and the paper says so.
- **H3C-C, equal-EV twins:** the exact comparison `ev != 0` keeps one choices13k problem whose EV difference is below 1e-6. This can move the higher-EV share by at most 0.23 points. If a drop lies within that distance of the 10-point limit, both versions are reported.
